#!/usr/bin/env python
# GNN3Coloring_plus.py
# --------------------------------------------------------------
import argparse, random, math
from itertools import combinations

import networkx as nx
import numpy as np
import torch
from torch import nn
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import (
    GraphConv, GINConv, TransformerConv, global_mean_pool
)
from torch_geometric.explain import Explainer, GNNExplainer
from sklearn.metrics import classification_report, confusion_matrix

# ------------------------------  Graph generators ------------------------- #

def random_3_colorable(n, p):
    colors = np.random.randint(0, 3, n)
    G = nx.Graph()
    G.add_nodes_from(range(n))
    for u, v in combinations(range(n), 2):
        if colors[u] != colors[v] and random.random() < p:
            G.add_edge(u, v)
    G.graph['label'] = 1
    return G

def k4_blocked_graph(n, p):
    G = nx.complete_graph(4)
    for v in range(4, n):
        G.add_node(v)
    for u, v in combinations(range(4, n), 2):
        if random.random() < p:
            G.add_edge(u, v)
    for u in range(4, n):
        for v in range(4):
            if random.random() < p:
                G.add_edge(u, v)
    G.graph['label'] = 0
    return G

def hard_named_graphs():
    gs = []
    for G, lab in [
        (nx.petersen_graph(), 1),
        (nx.tutte_graph(),    1),
        (nx.mycielski_graph(4),0),
        (nx.mycielskian(nx.mycielskian(nx.mycielskian(nx.cycle_graph(5)))),0),
        (nx.kneser_graph(6, 2), 0)
    ]:
        G.graph['label'] = lab
        gs.append(G)
    return gs

def build_dataset(num_each=250, n_min=10, n_max=60, p=0.25,
                  include_hard=True, oversample=0):
    ds = []
    for _ in range(num_each):
        ds.extend([
            random_3_colorable(random.randint(n_min, n_max), p),
            k4_blocked_graph(random.randint(n_min, n_max), p)
        ])
    if include_hard:
        hard = hard_named_graphs()
        ds.extend(hard)
        if oversample > 0:
            ds.extend([g.copy() for g in hard for _ in range(oversample)])
    random.shuffle(ds)
    return ds

# ------------------------------  Feature builder -------------------------- #

def tri_count(G, v):
    nbrs = set(G[v])
    return sum(1 for u, w in combinations(nbrs, 2) if G.has_edge(u, w))

def spectral_embeddings(G, k):
    if k == 0 or G.number_of_nodes() == 0:
        return np.zeros((G.number_of_nodes(), 0))
    L = nx.normalized_laplacian_matrix(G).todense()
    eigvals, eigvecs = np.linalg.eigh(L)
    idx = np.argsort(eigvals)[1:k+1]   # skip the zero eigenvalue
    return np.asarray(eigvecs[:, idx])

def convert_graphs(graphs, k_eig=3, ablate=False):
    # pre‑compute global degree max for one‑hot (if we keep it)
    max_deg = max(dict(G.degree()).get(v, 0) for G in graphs for v in G.nodes)

    pyg = []
    for G in graphs:
        n = G.number_of_nodes()
        # structural scalars
        deg      = np.array([G.degree(v)            for v in G.nodes])[:, None]
        log_deg  = np.log(deg + 1)
        clust    = np.array([nx.clustering(G, v)     for v in G.nodes])[:, None]
        tris     = np.array([tri_count(G, v)         for v in G.nodes])[:, None]
        spec     = spectral_embeddings(G, k_eig)

        feats = np.hstack([deg, log_deg, clust, tris, spec])
        if ablate:
            feats = np.ones((n, 1))                    # ablation
        x = torch.tensor(feats, dtype=torch.float)

        # edge_index robust construction
        edges = list(G.edges)
        if len(edges) == 0:
            edge_index = torch.empty((2, 0), dtype=torch.long)
        else:
            edge_index = torch.tensor(edges, dtype=torch.long)
            if edge_index.dim() > 2:
                edge_index = edge_index.view(-1, 2)
            edge_index = edge_index.t().contiguous()
            edge_index = torch.cat([edge_index, edge_index[[1, 0], :]], dim=1)

        y = torch.tensor([G.graph['label']], dtype=torch.long)
        pyg.append(Data(x=x, edge_index=edge_index, y=y))
    return pyg

# ------------------------------  Models ----------------------------------- #

class NetGNN(nn.Module):
    def __init__(self, model_type, in_dim, layers=4, hidden=96, heads=4):
        super().__init__()
        self.mtype = model_type
        self.convs = nn.ModuleList()

        if model_type == 'gcn':
            self.convs.append(GraphConv(in_dim, hidden))
            for _ in range(layers - 2):
                self.convs.append(GraphConv(hidden, hidden))
            self.convs.append(GraphConv(hidden, hidden))
        elif model_type == 'gin':
            nn_lin = lambda i, o: nn.Sequential(nn.Linear(i, o), nn.ReLU(),
                                                nn.Linear(o, o))
            self.convs.append(GINConv(nn_lin(in_dim, hidden)))
            for _ in range(layers - 1):
                self.convs.append(GINConv(nn_lin(hidden, hidden)))
        elif model_type == 'transformer':
            self.convs.append(TransformerConv(in_dim, hidden//heads, heads=heads))
            for _ in range(layers - 1):
                self.convs.append(TransformerConv(hidden, hidden//heads, heads=heads))
        else:
            raise ValueError("model_type must be gcn/gin/transformer")

        self.lin = nn.Linear(hidden, 2)
        self.act = nn.ReLU()

    def forward(self, data):
        x = data.x
        for conv in self.convs:
            x = self.act(conv(x, data.edge_index))
        x = global_mean_pool(x, data.batch)
        return self.lin(x)

# ------------------------------  Train & eval ----------------------------- #

def run_epoch(model, loader, device, opt=None):
    train = opt is not None
    if train:
        model.train()
    else:
        model.eval()
    total, ys, yh = 0.0, [], []
    loss_fn = nn.CrossEntropyLoss()
    for data in loader:
        data = data.to(device)
        out = model(data)
        if train:
            loss = loss_fn(out, data.y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item() * data.num_graphs
        ys.extend(data.y.cpu())
        yh.extend(out.argmax(1).cpu())
    if train:
        return total / len(loader.dataset)
    return torch.tensor(ys), torch.tensor(yh)

# ------------------------------  Main ------------------------------------- #

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",   choices=['gcn', 'gin', 'transformer'], default='gin')
    ap.add_argument("--layers",  type=int, default=5)
    ap.add_argument("--hidden",  type=int, default=96)
    ap.add_argument("--k_eig",   type=int, default=3, help="spectral dims")
    ap.add_argument("--warmup",  type=int, default=10, help="epochs on easy subset first")
    ap.add_argument("--epochs",  type=int, default=60)
    ap.add_argument("--oversample", type=int, default=3, help="duplicate each hard graph k times")
    ap.add_argument("--device",  type=str, default='cpu')
    ap.add_argument("--ablate",  action='store_true')
    ap.add_argument("--explain", action='store_true')
    args = ap.parse_args()

    # build datasets
    easy_graphs = build_dataset(include_hard=False)
    full_graphs = build_dataset(include_hard=True, oversample=args.oversample)
    easy_ds  = convert_graphs(easy_graphs, args.k_eig, args.ablate)
    full_ds  = convert_graphs(full_graphs, args.k_eig, args.ablate)

    # splits
    random.shuffle(easy_ds); random.shuffle(full_ds)
    def split(ds):
        n = len(ds); a, b = int(.8*n), int(.9*n)
        return ds[:a], ds[a:b], ds[b:]
    easy_train, easy_val, _   = split(easy_ds)
    full_train, full_val, full_test = split(full_ds)

    # loaders
    easy_loader  = DataLoader(easy_train, batch_size=32, shuffle=True)
    easy_vloader = DataLoader(easy_val,   batch_size=32)
    train_loader = DataLoader(full_train, batch_size=32, shuffle=True)
    val_loader   = DataLoader(full_val,   batch_size=32)
    test_loader  = DataLoader(full_test,  batch_size=32)

    # model
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    in_dim = full_ds[0].num_node_features
    model  = NetGNN(args.model, in_dim, args.layers, args.hidden).to(device)
    opt    = torch.optim.Adam(model.parameters(), lr=1e-3)

    # curriculum training
    for epoch in range(1, args.epochs+1):
        if epoch <= args.warmup:
            loss = run_epoch(model, easy_loader,  device, opt)
            yv, yhv = run_epoch(model, easy_vloader, device)
            acc = (yv==yhv).float().mean()*100
            print(f"WU {epoch:02d}: loss={loss:.3f} val‑acc={acc:.1f}%")
        else:
            loss = run_epoch(model, train_loader, device, opt)
            yv, yhv = run_epoch(model, val_loader, device)
            acc = (yv==yhv).float().mean()*100
            print(f"EP {epoch:02d}: loss={loss:.3f} val‑acc={acc:.1f}%")

    # test
    yt, yht = run_epoch(model, test_loader, device)
    print("\n--- Test Report ---")
    print(classification_report(yt, yht, digits=3))
    print("Confusion matrix:\n", confusion_matrix(yt, yht))

    # explainability
    if args.explain:
        ex = Explainer(model=model,
                       algorithm=GNNExplainer(epochs=200),
                       explanation_type='model',
                       node_mask_type='attributes',
                       edge_mask_type='object')
        for i, data in enumerate(random.sample(full_test, 3), 1):
            data = data.to(device)
            exp = ex(data.x, data.edge_index)
            print(f"\nGraph {i}: pred={model(data).argmax().item()}, true={data.y.item()}")
            top = exp.edge_mask.cpu().numpy().argsort()[-10:][::-1]
            for r, idx in enumerate(top, 1):
                u,v = data.edge_index[:, idx].tolist()
                print(f"  #{r:02d} edge({u},{v}) importance={exp.edge_mask[idx]:.3f}")
