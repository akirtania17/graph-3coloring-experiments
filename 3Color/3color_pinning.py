import numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, PathPatch
from matplotlib.path import Path
import networkx as nx

# --- Hyperbolic Geometry Helper Functions (same as before) ---

def plot_poincare_disk():
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_xlim(-1.1, 1.1)
    ax.set_ylim(-1.1, 1.1)
    ax.set_aspect('equal', adjustable='box')
    ax.axis('off')
    disk = Circle((0, 0), 1, edgecolor='black', facecolor='none', lw=2)
    ax.add_patch(disk)
    return ax

def plot_geodesic(p1, p2, ax, color='gray', lw=2):
    p1, p2 = np.array(p1), np.array(p2)
    if np.allclose(np.cross(p1, p2), 0):
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], color=color, lw=lw)
        return None
    A = np.array([[p1[0], p1[1]], [p2[0], p2[1]]])
    B = np.array([(1 + np.dot(p1, p1))/2, (1 + np.dot(p2, p2))/2])
    center = np.linalg.solve(A, B)
    radius = np.sqrt(np.dot(center, center) - 1)
    v1, v2 = p1 - center, p2 - center
    angle1, angle2 = np.arctan2(v1[1], v1[0]), np.arctan2(v2[1], v2[0])
    if angle1 > angle2: angle1, angle2 = angle2, angle1
    if angle2 - angle1 > np.pi: angle1, angle2 = angle2, angle1 - 2*np.pi
    arc = Path.arc(angle1*180/np.pi, angle2*180/np.pi)
    path = Path(arc.vertices * radius + center, arc.codes)
    ax.add_patch(PathPatch(path, edgecolor=color, facecolor='none', lw=lw))
    return {'center': center, 'radius': radius, 'angles': (angle1, angle2)}

def shade_forbidden_region(geo, p_forbidden, ax, color):
    if geo is None: return # Not an arc
    center, radius, angles = geo['center'], geo['radius'], geo['angles']
    theta = np.linspace(angles[0], angles[1], 200)
    arc_points = np.vstack([center[0] + radius * np.cos(theta), 
                            center[1] + radius * np.sin(theta)]).T
    v_forbidden = p_forbidden - center
    v_arc_mid = arc_points[len(arc_points)//2] - center
    if np.dot(v_forbidden, v_forbidden) < np.dot(v_arc_mid, v_arc_mid):
        poly_points = np.vstack([arc_points, [center]])
    else:
        outer_theta = np.linspace(0, 2*np.pi, 200)
        outer_circle = np.vstack([1.5*np.cos(outer_theta), 1.5*np.sin(outer_theta)]).T
        poly_points = np.vstack([arc_points, outer_circle[::-1]])
    ax.add_patch(plt.Polygon(poly_points, color=color, alpha=0.3, ec='none'))

# --- Graph and Constraint Setup ---

def create_graph(graph_type='K3'):
    """Creates a NetworkX graph based on the specified type."""
    G = nx.Graph()
    if graph_type == 'K3': # The non-3-colorable triangle
        G.add_edges_from([(1, 2), (2, 3), (3, 1)])
    elif graph_type == 'Path3': # A 3-colorable path
        G.add_edges_from([(1, 2), (2, 3)])
    elif graph_type == 'Square': # A 2-colorable (and thus 3-colorable) square
        G.add_edges_from([(1,2), (2,3), (3,4), (4,1)])
    return G

# Define the geometric "separators" for each color constraint.
# An edge in the graph will activate these constraints.
color_separators = {
    'Red': {'endpoints': [(-0.9, 0.1), (0.9, 0.1)], 'forbidden_pt': (0, -0.5), 'color': 'red'},
    'Green': {'endpoints': [(-0.5, -0.8), (0.9, -0.2)], 'forbidden_pt': (0.5, 0.5), 'color': 'green'},
    'Blue': {'endpoints': [(-0.5, 0.8), (0.3, -0.9)], 'forbidden_pt': (-0.5, -0.5), 'color': 'blue'},
}

# --- Main Visualization ---

# CHOOSE WHICH GRAPH TO TEST: 'K3', 'Path3', or 'Square'
graph_to_test = nx.petersen_graph()
G = create_graph(graph_to_test)
ax = plot_poincare_disk()
ax.set_title(f"Hyperbolic Constraints for Graph: {graph_to_test}", fontsize=14)

# For a K3 graph, there's a constraint for each color.
# For a simpler graph, we can activate constraints selectively.
# This logic is a simplification for visualization. A real embedding is more complex.
activated_constraints = set()
if G.has_edge(1,2):
    activated_constraints.add('Red')
if G.has_edge(2,3):
    activated_constraints.add('Green')
if G.has_edge(3,1) or G.has_edge(3,4): # Add some complexity for K3 and Square
    activated_constraints.add('Blue')


for color_name in activated_constraints:
    sep = color_separators[color_name]
    geo = plot_geodesic(sep['endpoints'][0], sep['endpoints'][1], ax, color=sep['color'], lw=2.5)
    shade_forbidden_region(geo, sep['forbidden_pt'], ax, color=sep['color'])
    
# Plot the graph structure for reference (optional)
pos = nx.spring_layout(G)
nx.draw(G, pos, ax=ax, with_labels=True, font_color='white', font_weight='bold',
        node_color='black', edge_color='white', width=2)

plt.show()