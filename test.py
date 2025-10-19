import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, ReLU
from tensorflow.keras import Model
import numpy as np
import os
import sys

# --- Configuration (Must match training configuration!) ---
CONFIG = {
    'feature_dim': 1024, 
    'num_segments': 32,
    # NOTE: This path MUST match the path used to save the model in vad_training_tf.py
    'model_path': 'best_anomaly_model_tf.h5', 
    'device': 'GPU' if tf.config.list_physical_devices('GPU') else 'CPU'
}

# ----------------------------------------------------------------------------------
# 1. MODEL ARCHITECTURE (Must be exactly the same as the trained model!)
# ----------------------------------------------------------------------------------

class AnomalyRankModel(Model):
    """
    The clip-level predictor head, implemented as a standard Keras Model.
    Input: (None, T, D), Output: (None, T, 1)
    """
    def __init__(self, input_size):
        super(AnomalyRankModel, self).__init__()
        # 1. Feature Reduction/Embedding Layer
        self.feature_reducer = tf.keras.Sequential([
            Dense(512),
            ReLU(),
            Dropout(0.7)
        ])
        
        # 2. Anomaly Score Prediction Layer
        self.score_predictor = tf.keras.Sequential([
            Dense(32),
            ReLU(),
            Dropout(0.7),
            Dense(1, activation='sigmoid') # Sigmoid scales output between 0 and 1
        ])
        
    def call(self, x):
        """Processes batch input (B, T, D)"""
        # Reshape to (B * T, D) for linear layer processing
        B, T, D = tf.shape(x)[0], tf.shape(x)[1], tf.shape(x)[2]
        x_flat = tf.reshape(x, [-1, D])
        
        # 1. Reduce features: (B*T, D) -> (B*T, 512)
        h = self.feature_reducer(x_flat)
        
        # 2. Predict anomaly score: (B*T, 512) -> (B*T, 1)
        scores_flat = self.score_predictor(h)
        
        # Reshape back to (B, T, 1)
        scores = tf.reshape(scores_flat, [B, T, 1])
        
        return scores

# ----------------------------------------------------------------------------------
# 2. INFERENCE LOGIC
# ----------------------------------------------------------------------------------

def load_and_preprocess_features(feature_file_path):
    """Loads a single .npy feature file and applies padding/truncation."""
    try:
        features = np.load(feature_file_path).astype(np.float32)
    except FileNotFoundError:
        print(f"Error: Feature file not found at {feature_file_path}. Please check the path.")
        return None, None

    # Apply same padding/truncation logic as in the training Dataset
    if features.shape[0] > CONFIG['num_segments']:
        features = features[:CONFIG['num_segments'], :]
        print(f"Features truncated from {features.shape[0]} to {CONFIG['num_segments']} segments.")
    elif features.shape[0] < CONFIG['num_segments']:
        padding = np.zeros(
            (CONFIG['num_segments'] - features.shape[0], CONFIG['feature_dim']), 
            dtype=np.float32
        )
        features = np.concatenate([features, padding], axis=0)
        print(f"Features padded from {features.shape[0]} to {CONFIG['num_segments']} segments.")

    # Convert to Tensor, ensure correct shape (1, T, D) for single video batch
    features_tensor = tf.expand_dims(features, axis=0)
    return features_tensor, os.path.basename(feature_file_path)

def create_dummy_feature_file(path):
    """Creates a dummy file for initial testing if none is provided."""
    dummy_features = np.random.rand(CONFIG['num_segments'], CONFIG['feature_dim']).astype(np.float32) * 0.1
    # Introduce a strong anomaly signal in the middle clips (e.g., clips 10-15)
    anomaly_patch = np.random.rand(6, CONFIG['feature_dim']).astype(np.float32) * 0.9 + 0.1
    dummy_features[10:16] = anomaly_patch
    np.save(path, dummy_features)
    print(f"Created a sample feature file: {path} for demonstration.")
    return path

def run_inference(feature_file_path):
    """Loads the model and performs inference on a single video feature file."""
    
    # 1. Initialize and Load Model
    model = AnomalyRankModel(CONFIG['feature_dim'])

    # We need to call the model once with dummy data to build its weights before loading
    dummy_input = np.zeros((1, CONFIG['num_segments'], CONFIG['feature_dim']), dtype=np.float32)
    _ = model(dummy_input)

    if not os.path.exists(CONFIG['model_path']):
        print(f"\n--- ERROR ---")
        print(f"Model weights file '{CONFIG['model_path']}' not found.")
        print("Please run the training script (`vad_training_tf.py`) first to save the weights.")
        return

    try:
        model.load_weights(CONFIG['model_path'])
        print(f"Successfully loaded trained model weights from {CONFIG['model_path']}")
    except Exception as e:
        print(f"Failed to load model weights: {e}")
        return

    # 2. Load and Preprocess Sample Features
    features_tensor, file_name = load_and_preprocess_features(feature_file_path)

    if features_tensor is None:
        return

    # 3. Perform Inference
    print("\nRunning inference...")
    # scores shape: (1, Num_Segments, 1)
    scores = model.predict(features_tensor, verbose=0)

    # Extract results
    clip_scores = scores.squeeze()
    
    # Video-level anomaly score is the max of all clip scores
    video_score = np.max(clip_scores)
    
    # 4. Display Results
    print("\n" + "="*50)
    print(f"VIDEO ANOMALY DETECTION RESULTS")
    print(f"File: {file_name}")
    print(f"Max Anomaly Score (Video-level Prediction): {video_score:.4f}")
    print("="*50)
    print("CLIP-LEVEL ANOMALY SCORES (Score > 0.5 indicates anomaly):")
    
    for i, score in enumerate(clip_scores):
        anomaly_indicator = " *** ANOMALY ***" if score > 0.5 else ""
        print(f"Clip {i+1:02d} ({i*2}-{i*2+2} sec): {score:.4f}{anomaly_indicator}") # Assuming 2-second clips
        
    print("="*50)
    
# ------------------------------------------------
# MAIN EXECUTION
# ------------------------------------------------

if __name__ == '__main__':
    # Set the device policy
    if CONFIG['device'] == 'GPU':
        gpus = tf.config.list_physical_devices('GPU')
        if gpus:
            try:
                tf.config.experimental.set_memory_growth(gpus[0], True)
            except RuntimeError as e:
                print(e)

    if len(sys.argv) < 2:
        print("\nUsage: python test.py <path_to_feature_file.npy>")
        # Create and use a dummy file if no argument is provided for easy testing
        sample_feature_path = 'Sample_Test_Video_Features_TF.npy'
        if not os.path.exists(sample_feature_path):
            create_dummy_feature_file(sample_feature_path)
        run_inference(sample_feature_path)
    else:
        run_inference(sys.argv[1])
