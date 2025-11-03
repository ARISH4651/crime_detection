import cv2
import os

# Path to your dataset
dataset_dir = 'DCSASS Dataset'
output_dir = 'extracted_frames'
os.makedirs(output_dir, exist_ok=True)

# List of class folders to process
classes = ['Abuse', 'Arson', 'Explosion', 'Fighting']

video_extensions = ('.mp4', '.avi', '.mov', '.mkv')

for class_name in classes:
    class_path = os.path.join(dataset_dir, class_name)
    if not os.path.isdir(class_path):
        continue
    # Walk through all subfolders and files
    for root, dirs, files in os.walk(class_path):
        for video_file in files:
            if video_file.endswith(video_extensions):
                video_path = os.path.join(root, video_file)
                print(f'Processing: {video_path}')
                cap = cv2.VideoCapture(video_path)
                if not cap.isOpened():
                    print(f'Warning: Cannot open {video_path}')
                    continue
                frame_idx = 0
                # Output directory: keep class and subfolder structure
                rel_path = os.path.relpath(root, dataset_dir)
                video_output_dir = os.path.join(output_dir, rel_path, os.path.splitext(video_file)[0])
                os.makedirs(video_output_dir, exist_ok=True)
                while True:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    frame_path = os.path.join(video_output_dir, f'frame_{frame_idx:04d}.jpg')
                    cv2.imwrite(frame_path, frame)
                    frame_idx += 1
                cap.release()
                print(f'Extracted {frame_idx} frames from {video_file}')
