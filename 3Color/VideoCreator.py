import os
from moviepy.editor import ImageSequenceClip
# PIL (Pillow) is often used by moviepy implicitly for image handling,
# no direct usage here but good to know it's a dependency for moviepy.
from PIL import Image 

def combine_png_frames_to_video(
    input_folder,
    output_filename="output_video.mp4",
    fps=30,  # Frames per second
    start_frame=0,
    end_frame=11999, # Assuming 0-indexed frames, 12000 frames means up to index 11999
    frame_prefix="frame_", # e.g., "frame_0000.png", "frame_0001.png"
    frame_suffix=".png",
    codec="libx264", # H.264 codec for good compression and quality for MP4
    audio=False # Set to True if you have an audio track to add later
):
    """
    Combines a sequence of PNG frames into a video.

    Args:
        input_folder (str): The path to the folder containing the PNG frames.
        output_filename (str): The desired output video filename (e.g., "my_animation.mp4").
        fps (int): Frames per second for the output video.
        start_frame (int): The starting index of your frames (e.g., 0 if your first frame is frame_0000.png).
        end_frame (int): The ending index of your frames (e.g., 11999 for 12000 frames).
        frame_prefix (str): The prefix of your frame filenames (e.g., "frame_").
        frame_suffix (str): The suffix of your frame filenames (e.g., ".png").
        codec (str): The video codec to use. 'libx264' is a good choice for MP4.
        audio (bool): Whether to include an audio track. Set to False if no audio.
    """
    frame_paths = []
    print(f"Collecting frame paths from: {input_folder}")

    # Determine padding for frame numbers (e.g., 0000 for 12000 frames, 000 for 1000 frames)
    # This calculation ensures correct zero-padding based on the highest frame number.
    num_digits = len(str(end_frame))

    for i in range(start_frame, end_frame + 1):
        # Format the frame number with leading zeros (e.g., 0 becomes 0000)
        frame_number_str = str(i).zfill(num_digits)
        frame_filename = f"{frame_prefix}{frame_number_str}{frame_suffix}"
        full_path = os.path.join(input_folder, frame_filename)
        
        if os.path.exists(full_path):
            frame_paths.append(full_path)
        else:
            # This warning is crucial for debugging if frames are still missing
            print(f"Warning: Frame not found - {full_path}. Skipping.")

    if not frame_paths:
        print("Error: No frames found. Please double-check your input folder path and frame naming convention.")
        print(f"Expected folder: {input_folder}")
        print(f"Expected frame pattern (e.g.): {frame_prefix}XXXX{frame_suffix} where XXXX is zero-padded number.")
        return

    print(f"Found {len(frame_paths)} frames. Proceeding to create video...")

    try:
        # Create a video clip from the image sequence
        clip = ImageSequenceClip(frame_paths, fps=fps)

        # Write the video file
        print(f"Writing video to: {output_filename}")
        clip.write_videofile(
            output_filename,
            fps=fps,
            codec=codec,
            audio=audio, # Set to False if you don't have an audio track
            preset="medium" # You can change this for faster (ultrafast) or higher quality (slow, veryslow)
        )
        print(f"Video '{output_filename}' created successfully!")
    except Exception as e:
        print(f"An error occurred during video creation: {e}")
        print("Common reasons for this error include FFmpeg not being correctly installed or accessible by moviepy.")
        print("If you installed moviepy with 'pip', you might need to install FFmpeg separately.")
        print("Installing moviepy via 'conda install -c conda-forge moviepy' often handles FFmpeg automatically.")


# --- Configuration (YOUR INFO PLUGGED IN HERE) ---
if __name__ == "__main__":
    # The exact path to your folder containing the PNG frames
    # Using 'r' before the string creates a raw string, preventing issues with backslashes on Windows.
    input_folder = r"C:\Users\akirt\OneDrive\Desktop\3Color\temp_frames"

    # The desired name for your output video file
    output_video_name = "my_animation.mp4"

    # Frames per second for the output video (e.g., 24, 25, 30, 60)
    frames_per_second = 30 
    
    # Total number of frames you have (based on your input)
    total_frames = 2000 
    
    # The starting index of your frames (your first frame is 'frame_0000.png')
    first_frame_index = 0 
    
    # The ending index of your frames (for 12000 frames starting at 0, this is 11999)
    last_frame_index = total_frames - 1 

    # The prefix of your frame filenames (e.g., "frame_")
    frame_name_prefix = "frame_" 
    
    # The suffix/extension of your frame filenames (e.g., ".png")
    frame_name_suffix = ".png"

    # Call the function to combine the frames into a video
    combine_png_frames_to_video(
        input_folder=input_folder,
        output_filename=output_video_name,
        fps=frames_per_second,
        start_frame=first_frame_index,
        end_frame=last_frame_index,
        frame_prefix=frame_name_prefix,
        frame_suffix=frame_name_suffix
    )