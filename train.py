import tensorflow as tf
from tensorflow.keras.layers import Dense, Dropout, ReLU
from tensorflow.keras.utils import Sequence
from tensorflow.keras import Model
import numpy as np
import os
from tqdm import tqdm
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score

# --- Configuration ---
CONFIG = {
    'feature_dim': 1024, # I3D features are typically 1024-dimensional
    'num_segments': 32,  # Each video will be segmented into 32 clips
    'num_epochs': 5,
    'batch_size': 30,
    'learning_rate': 0.001,
    'mil_smoothness_lambda': 8e-5, # Penalty for adjacent clip score differences (temporal smoothness)
    'mil_sparsity_lambda': 8e-5,    # Penalty for too many non-zero anomaly scores (sparsity)
    'data_path': './UCF_CRIME_I3D_Features', # Directory to store/load feature files
    'log_interval': 10,
    # TensorFlow automatically manages device placement, but we set a global policy
    'device': 'GPU' if tf.config.list_physical_devices('GPU') else 'CPU'
}

# ----------------------------------------------------------------------------------
# 1. DATA UTILITIES (Using Keras Sequence for efficient loading)
# ----------------------------------------------------------------------------------

def create_simulated_feature_files(data_path, num_videos=100):
    """
    Creates dummy .npy feature files for immediate testing. 
    (Remove this function call if you have real features.)
    """
    print("Creating simulated feature files...")
    os.makedirs(data_path, exist_ok=True)
    anomalies = ['Fighting', 'Abuse', 'Shoplifting', 'Arson']
    
    for i in range(num_videos):
        # Shape: (Num_Segments, Feature_Dimension)
        features = np.random.rand(CONFIG['num_segments'], CONFIG['feature_dim']).astype(np.float32)
        
        # 50% Normal, 50% Anomalous (based on file name)
        if i < num_videos // 2:
             file_name = f"Normal_Video_{i:03d}.npy"
        else:
            anomaly_type = anomalies[i % len(anomalies)]
            file_name = f"{anomaly_type}_{i:03d}.npy"
            
        np.save(os.path.join(data_path, file_name), features)

    print(f"Simulated {num_videos} files created successfully in {data_path}")

class UCFCrimeDataSequence(Sequence):
    """
    Keras Sequence for loading pre-extracted I3D features in batches. 
    It handles file loading, preprocessing (padding/truncation), and labeling.
    """
    def __init__(self, feature_files, batch_size, shuffle=True):
        self.feature_files = feature_files
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.on_epoch_end()
        self.feature_dir = CONFIG['data_path']

    def __len__(self):
        # Number of batches per epoch
        return int(np.floor(len(self.feature_files) / self.batch_size))

    def __getitem__(self, index):
        # Get batch indexes
        indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        
        # Load data for this batch
        batch_files = [self.feature_files[k] for k in indexes]
        
        X = [] # Features
        Y = [] # Labels
        
        for file_name in batch_files:
            file_path = os.path.join(self.feature_dir, file_name)
            features = np.load(file_path).astype(np.float32)

            # Pad/Truncate logic
            if features.shape[0] > CONFIG['num_segments']:
                features = features[:CONFIG['num_segments'], :]
            elif features.shape[0] < CONFIG['num_segments']:
                padding = np.zeros(
                    (CONFIG['num_segments'] - features.shape[0], features.shape[1]), 
                    dtype=np.float32
                )
                features = np.concatenate([features, padding], axis=0)

            # Video-level label: 0 for Normal, 1 for Anomalous (based on 'Normal' in filename)
            label = 0 if 'Normal' in file_name else 1
            
            X.append(features)
            Y.append(label)
        
        X = np.array(X)
        Y = np.array(Y)

        # Keras requires inputs (X) and targets (Y)
        return X, Y

    def on_epoch_end(self):
        # Updates indexes after each epoch
        self.indexes = np.arange(len(self.feature_files))
        if self.shuffle:
            np.random.shuffle(self.indexes)

# ----------------------------------------------------------------------------------
# 2. MODEL ARCHITECTURE (Anomaly Classifier Head)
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
        """
        Processes batch input (B, T, D)
        """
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
# 3. CUSTOM MIL TRAINING MODEL
# ----------------------------------------------------------------------------------

class MILVADModel(Model):
    """
    Custom Keras Model that wraps the AnomalyRankModel and implements the 
    Multiple Instance Learning (MIL) loss calculation within its train_step.
    """
    def __init__(self, feature_dim, sparsity_lambda, smoothness_lambda):
        super(MILVADModel, self).__init__()
        self.anomaly_rank_model = AnomalyRankModel(feature_dim)
        self.sparsity_lambda = sparsity_lambda
        self.smoothness_lambda = smoothness_lambda
        # Must define an optimizer for Keras to handle gradient application
        self.optimizer_mil = tf.keras.optimizers.Adam(learning_rate=CONFIG['learning_rate'])
        self.compiled_metrics.update({'train_loss': tf.keras.metrics.Mean(name='train_loss')})

    @tf.function
    def compute_mil_loss(self, scores, labels):
        """
        Calculates the MIL loss using TensorFlow operations.
        :param scores: Predicted clip anomaly scores (B, T, 1)
        :param labels: Video-level labels (B) where 0=Normal, 1=Anomalous
        """
        scores = tf.squeeze(scores, axis=-1) # Shape: (B, T)
        
        # Convert labels to boolean masks
        normal_mask = tf.equal(labels, 0)
        anomaly_mask = tf.equal(labels, 1)
        
        # Split scores based on video label
        normal_scores = tf.boolean_mask(scores, normal_mask)
        anomaly_scores = tf.boolean_mask(scores, anomaly_mask)
        
        # --- 1. Ranking Loss (Main MIL Objective) ---
        
        # Calculate max score for each video
        max_scores_all = tf.reduce_max(scores, axis=1)
        
        # Separate max scores for normal and anomalous videos
        max_anom_scores = tf.boolean_mask(max_scores_all, anomaly_mask)
        max_norm_scores = tf.boolean_mask(max_scores_all, normal_mask)
        
        L_rank = tf.constant(0.0, dtype=tf.float32)
        
        # Loss for anomalous bags: penalize if max score is low (max(0, 1 - max_anom_scores))
        if tf.size(max_anom_scores) > 0:
            loss_anom = tf.reduce_mean(tf.maximum(0.0, 1.0 - max_anom_scores))
            L_rank = L_rank + loss_anom
            
        # Loss for normal bags: penalize if max score is high (reduce_mean(max_norm_scores))
        if tf.size(max_norm_scores) > 0:
            loss_norm = tf.reduce_mean(max_norm_scores)
            L_rank = L_rank + loss_norm

        # --- 2. Sparsity Constraint (L_sparsity) ---
        L_sparsity = tf.constant(0.0, dtype=tf.float32)
        if tf.size(anomaly_scores) > 0:
            # Mean of (Sum of scores for each anomalous video / T)
            T_anom = tf.cast(tf.shape(anomaly_scores)[1], tf.float32)
            L_sparsity = tf.reduce_mean(tf.reduce_sum(anomaly_scores, axis=1) / T_anom)
            
        # --- 3. Smoothness Constraint (L_smoothness) ---
        L_smoothness = tf.constant(0.0, dtype=tf.float32)
        if tf.size(anomaly_scores) > 0:
            # Difference between adjacent scores along the time dimension
            diff_scores = anomaly_scores[:, 1:] - anomaly_scores[:, :-1]
            L_smoothness = tf.reduce_mean(tf.reduce_sum(diff_scores ** 2, axis=1))
        
        # --- Total Loss ---
        total_loss = L_rank + self.sparsity_lambda * L_sparsity + self.smoothness_lambda * L_smoothness
        
        return total_loss

    @tf.function
    def train_step(self, data):
        """Custom training step for MIL loss."""
        features, labels = data
        
        with tf.GradientTape() as tape:
            # Forward pass: get clip scores
            scores = self.anomaly_rank_model(features, training=True)
            
            # Calculate MIL Loss
            loss = self.compute_mil_loss(scores, labels)

        # Compute gradients and apply them
        trainable_vars = self.anomaly_rank_model.trainable_variables
        gradients = tape.gradient(loss, trainable_vars)
        self.optimizer_mil.apply_gradients(zip(gradients, trainable_vars))

        # Update and return metrics
        self.compiled_metrics['train_loss'].update_state(loss)
        return {'loss': self.compiled_metrics['train_loss'].result()}

    # Include a simple predict method for testing/evaluation
    def call(self, inputs):
        return self.anomaly_rank_model(inputs, training=False)

# ----------------------------------------------------------------------------------
# 4. EVALUATION FUNCTION
# ----------------------------------------------------------------------------------

def evaluate_model(model, data_sequence):
    """
    Evaluates the model and computes the Video-level AUC.
    AUC is computed on video-level max scores.
    """
    all_max_scores = []
    all_labels = []

    # Iterate over the data sequence (test set)
    for features, labels in tqdm(data_sequence, desc="Evaluating", unit="batch"):
        # Predict scores (scores shape: B, T, 1)
        scores = model(features).numpy() 
        
        # Video-level score is the max clip score (B)
        max_scores = np.max(scores.squeeze(), axis=1)
        
        all_max_scores.extend(max_scores)
        all_labels.extend(labels)

    try:
        # Calculate ROC AUC score
        auc = roc_auc_score(all_labels, all_max_scores)
        return auc
    except ValueError:
        print("Warning: Only one class present in test set. AUC calculation is not meaningful.")
        return 0.5

# ----------------------------------------------------------------------------------
# 5. MAIN EXECUTION
# ----------------------------------------------------------------------------------

def main():
    print(f"--- Video Anomaly Detection (I3D + MIL) using TensorFlow ---")
    print(f"Using device: {CONFIG['device']}")
    
    # --- Data Preparation ---
    # NOTE: Uncomment the next line if you need to create dummy files for testing
    create_simulated_feature_files(CONFIG['data_path'], num_videos=100) 
    
    feature_files = [f for f in os.listdir(CONFIG['data_path']) if f.endswith('.npy')]

    if len(feature_files) == 0:
        print("\n--- ERROR: NO FEATURE FILES FOUND ---")
        print(f"Directory '{CONFIG['data_path']}' is empty. Please place your .npy features here.")
        return 
        
    print(f"\nFound {len(feature_files)} videos. Splitting data...")
    
    # Split the list of filenames (80% train, 20% test)
    train_files, test_files = train_test_split(
        feature_files, test_size=0.2, random_state=42
    )

    # Create Keras Data Sequences (DataLoaders)
    train_sequence = UCFCrimeDataSequence(train_files, CONFIG['batch_size'], shuffle=True)
    test_sequence = UCFCrimeDataSequence(test_files, CONFIG['batch_size'], shuffle=False)
    
    # --- Model Initialization ---
    model = MILVADModel(
        feature_dim=CONFIG['feature_dim'],
        sparsity_lambda=CONFIG['mil_sparsity_lambda'],
        smoothness_lambda=CONFIG['mil_smoothness_lambda']
    )

    # We need to build the model explicitly so Keras knows the input shape
    sample_input = np.zeros((1, CONFIG['num_segments'], CONFIG['feature_dim']), dtype=np.float32)
    model.build(input_shape=sample_input.shape)
    model.anomaly_rank_model.summary()
    
    # --- Training Loop ---
    best_auc = 0.0
    model_save_path = 'best_anomaly_model_tf.h5' # Use Keras convention for weights
    print("\nStarting Training...")
    
    for epoch in range(1, CONFIG['num_epochs'] + 1):
        # Training phase: use the custom train_step
        total_loss = 0
        
        # Use a Keras approach to iterate over the dataset for the custom train_step
        progress_bar = tqdm(train_sequence, desc=f"Epoch {epoch}/{CONFIG['num_epochs']} Training", unit="batch")
        
        for batch_features, batch_labels in progress_bar:
            result = model.train_step((batch_features, batch_labels))
            loss = result['loss'].numpy()
            total_loss += loss
            progress_bar.set_postfix({'Loss': f'{loss:.4f}'})

        avg_loss = total_loss / len(train_sequence)
        
        # Evaluation phase
        current_auc = evaluate_model(model, test_sequence)
        
        print(f"\n[Epoch {epoch}/{CONFIG['num_epochs']}] Avg Loss: {avg_loss:.4f} | Test AUC (Video-level): {current_auc:.4f}")
        
        # Save best model
        if current_auc > best_auc:
            best_auc = current_auc
            model.anomaly_rank_model.save_weights(model_save_path) # Save only the prediction head weights
            print(f"Model weights saved to '{model_save_path}' with new best AUC: {best_auc:.4f}")

    print("\n--- Training Complete ---")
    print(f"Final Best Test AUC: {best_auc:.4f}")
    
if __name__ == '__main__':
    # Set the device policy
    if CONFIG['device'] == 'GPU':
        tf.config.experimental.set_memory_growth(tf.config.list_physical_devices('GPU')[0], True)

    main()
