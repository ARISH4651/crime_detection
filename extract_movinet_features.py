"""
Extract MoViNet features from raw video files
This replaces I3D feature extraction completely
"""

import tensorflow as tf
import tensorflow_hub as hub
import numpy as np
import cv2
import os
from pathlib import Path
from tqdm import tqdm
import argparse

# --- Configuration ---
CONFIG = {
    # MoViNet model URL (A5, Stream-S is often a good default)
    'model_url': "https://tfhub.dev/tensorflow/movinet/a2/base/kinetics-600/classification/3",
    'input_size': (224, 224), # MoViNet default input size
    'num_frames': 50, # Number of frames to sample from each video
    'feature_dim': 2048, # Dimension of the output feature vector
    'output_dir': 'movinet_features' # Default output directory
}
# ---------------------


class MoViNetFeatureExtractor:
    """
    A class to handle the loading of the MoViNet model and the extraction
    of features from videos or folders of frames.
    """
    def __init__(self, model_url=CONFIG['model_url']):
        """Initializes the feature extractor by loading the MoViNet model."""
        print(f"Loading MoViNet model from: {model_url}")
        self.model = hub.load(model_url)
        # The state is required for the streaming version of the model
        # Base models do not require init_states
        print("MoViNet model loaded successfully.")
        print("Available model signatures:")
        print(self.model.signatures)

    def preprocess_video(self, video_path):
        """
        Preprocess video or folder of frames for MoViNet.
        Samples a fixed number of frames, resizes, normalizes, and converts to a tensor.
        """
        try:
            frames = []
            # If video_path is a directory, treat as folder of images
            if os.path.isdir(video_path):
                image_files = sorted([f for f in os.listdir(video_path) if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
                
                # Check for image files immediately to provide better warning
                if not image_files:
                    print(f"⚠️ Warning: Folder {video_path} found but contains no usable image files.")
                    return None
                    
                for img_file in image_files:
                    img_path = os.path.join(video_path, img_file)
                    frame = cv2.imread(img_path)
                    
                    if frame is None:
                        # Print which frame is corrupt and skip it.
                        print(f"❌ Corrupt file: cv2.imread failed for: {img_path}")
                        continue
                        
                    # BGR to RGB, resize, and normalize to [0, 1]
                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = cv2.resize(frame, CONFIG['input_size'])
                    frame = frame.astype(np.float32) / 255.0
                    frames.append(frame)
            # --- START of Video File Logic (no changes needed here) ---
            else:
                # Video file
                cap = cv2.VideoCapture(video_path)
                total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                # Sample 'num_frames' frames uniformly across the video
                frame_idxs = np.linspace(0, max(0, total_frames - 1), CONFIG['num_frames']).astype(int)
                for idx in frame_idxs:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                    ret, frame = cap.read()
                    
                    if not ret:
                        if frames:
                            frame = frames[-1].copy()
                        else:
                            frame = np.zeros((CONFIG['input_size'][0], CONFIG['input_size'][1], 3), dtype=np.uint8)

                    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    frame = cv2.resize(frame, CONFIG['input_size'])
                    frame = frame.astype(np.float32) / 255.0
                    frames.append(frame)
                cap.release()
            # --- END of Video File Logic ---
            
            # 1. PRIMARY CHECK: If no frames were successfully loaded, return None.
            if len(frames) == 0:
                print(f"⚠️ Warning: No valid frames could be loaded from {video_path}")
                return None
            
            # Pad with last good frame if fewer than CONFIG['num_frames'] were loaded
            while len(frames) < CONFIG['num_frames']:
                # The frames list is guaranteed to have at least one element due to the check above
                padding_frame = frames[-1]
                frames.append(padding_frame)
            
            # Stack frames and create a [1, num_frames, height, width, channels] tensor
            video_tensor = np.stack(frames[:CONFIG['num_frames']], axis=0)
            
            # 2. SECONDARY CHECK: If the entire tensor is all zeros (all black clip), return None.
            if np.all(video_tensor == 0.0):
                 print(f"❌ Critical Failure: Loaded frames from {video_path} are all black/zero. Skipping clip.")
                 return None
                 
            video_tensor = np.expand_dims(video_tensor, axis=0)
            
            return tf.constant(video_tensor, dtype=tf.float32)

        except Exception as e:
            print(f"❌ General Error loading video {video_path}: {e}")
            return None


    def extract_features(self, video_path):
        """Preprocesses video and runs MoViNet inference."""
        video_tensor = self.preprocess_video(video_path)
        if video_tensor is None:
            return None
        try:
                # Call the serving_default signature explicitly
                output = self.model.signatures['serving_default'](image=video_tensor)
                # Extract the classifier_head output (600-dim logits)
                features = output['classifier_head']
                return features.numpy().flatten()
        except tf.errors.InvalidArgumentError as e:
            print(f"❌ TensorFlow Invalid Argument Error processing {video_path}: {e}")
            return None
        except Exception as e:
            print(f"❌ Error during model inference for {video_path}: {e}")
            return None

# --- Main Logic Functions ---

def process_dataset(video_dir, output_dir, extension):
    """Iterates through video files and extracts features."""
    
    # Initialize the extractor
    extractor = MoViNetFeatureExtractor()

    # Recursively find all subfolders containing image frames
    frame_folders = []
    for root, dirs, files in os.walk(video_dir):
        # Only consider a directory if it contains image files
        image_files = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        if image_files:
            frame_folders.append(root)

    if not frame_folders:
        print(f"⚠️ No frame folders found in {video_dir}")
        return

    successful = 0
    failed = 0

    for folder in tqdm(frame_folders, desc="Extracting features"):
        try:
            # --- START OF MODIFICATION for resilience ---
            # Check if the folder exists and has contents before proceeding
            # This is an explicit check for skipping non-existent/empty folders
            if not Path(folder).exists() or not os.listdir(folder):
                print(f"❌ Skipping missing or empty folder: {folder}")
                failed += 1
                continue
            # --- END OF MODIFICATION ---
            
            # Output path mirrors input structure
            rel_path = os.path.relpath(folder, video_dir)
            out_path = Path(output_dir) / Path(rel_path).with_suffix('.npy')
            out_path.parent.mkdir(parents=True, exist_ok=True)

            # Skip if feature already exists
            if out_path.exists():
                successful += 1
                continue

            features = extractor.extract_features(folder)

            if features is None:
                # This block handles the failure reported by preprocess_video (len(frames) == 0)
                print(f"❌ Failed to extract: {folder}")
                failed += 1
                continue

            np.save(str(out_path), features)
            successful += 1

        except KeyboardInterrupt:
            print('\n⏸ Extraction interrupted by user')
            break
        except Exception as e:
            print(f"\n❌ General Error processing {folder}: {e}")
            failed += 1

    print(f"\n{'='*70}")
    print(f"✅ Successfully processed: **{successful}**")
    print(f"❌ Failed: **{failed}**")
    print(f"📁 Features saved to: **{output_dir}**")
    print(f"{'='*70}")


def main():
    """Parses command-line arguments and starts the feature extraction process."""
    parser = argparse.ArgumentParser(description='Extract MoViNet features from videos')
    parser.add_argument('--video_dir', type=str, required=True,
                        help='Directory containing video files (will search recursively)')
    parser.add_argument('--output_dir', type=str, default=CONFIG['output_dir'],
                        help='Directory to save extracted features (default: movinet_features)')
    parser.add_argument('--extension', type=str, default='mp4',
                        help='Video file extension (default: mp4)')
    
    args = parser.parse_args()
    
    print("="*70)
    print("🎬 MOVINET FEATURE EXTRACTION")
    print("="*70)
    print(f"Video directory: **{args.video_dir}**")
    print(f"Output directory: **{args.output_dir}**")
    print(f"Input size: {CONFIG['input_size']}")
    print(f"Frames per video: {CONFIG['num_frames']}")
    print(f"Feature dimension: {CONFIG['feature_dim']}")
    print("Model: A5 (Stream-S, Kinetics-600)")
    print("="*70)
    
    process_dataset(args.video_dir, args.output_dir, args.extension)

if __name__ == '__main__':
    # Example usage without arguments
    if len(os.sys.argv) == 1:
        print("\nUsage:")
        print("   python extract_movinet_features.py --video_dir <path_to_videos>")
        print("\nExample:")
        print("   python extract_movinet_features.py --video_dir 'D:/videos/dataset'")
        print("\nNote: This will extract MoViNet features and save them as .npy files")
    else:
        main()