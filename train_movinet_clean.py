"""
Clean MoViNet-based Anomaly Detection Training
No I3D dependencies - uses MoViNet features only
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import numpy as np
import os
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, precision_recall_fscore_support, confusion_matrix
from tqdm import tqdm
import glob
import cv2
import os


# Reproducibility
np.random.seed(42)
tf.random.set_seed(42)

# ============================================================================
# CONFIGURATION
# ============================================================================
CONFIG = {
    'data_path': r'movinet_features',  # MoViNet features directory
    'feature_dim': 600,  # MoViNet output dimension
    
    # Model architecture
    'hidden_dims': [256, 128, 64],
    'dropout_rate': 0.4,
    'l2_reg': 1e-4,
    
    # Training
    'batch_size': 16,
    'num_epochs': 100,
    'learning_rate': 1e-3,
    
    # Loss weights
    'bce_weight': 1.0,
    'margin_weight': 2.0,
    'margin': 0.3,
    
    # Early stopping
    'patience': 20,
    'min_delta': 0.01,
    
    # Outputs
    'model_path': 'movinet_anomaly_detector.weights.h5',
    'log_file': 'training_log.json'
}

# ============================================================================
# DATA GENERATOR
# ============================================================================
class FeatureDataGenerator(keras.utils.Sequence):
    """Generator for MoViNet features"""
    
    def __init__(self, file_list, batch_size, shuffle=True):
        self.file_list = file_list
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.indexes = np.arange(len(file_list))
        self.on_epoch_end()
    
    def __len__(self):
        return len(self.file_list) // self.batch_size
    
    def __getitem__(self, index):
        batch_indexes = self.indexes[index * self.batch_size:(index + 1) * self.batch_size]
        batch_files = [self.file_list[i] for i in batch_indexes]
        
        X, y = [], []
        for fname in batch_files:
            features = np.load(fname).astype(np.float32)
            
            # Verify feature dimension
            if features.shape[0] != CONFIG['feature_dim']:
                print(f"Warning: {fname} has unexpected shape {features.shape}")
                continue
            
            label = 0.0 if 'Normal' in fname or 'normal' in fname else 1.0
            X.append(features)
            y.append(label)
        
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)
    
    def on_epoch_end(self):
        if self.shuffle:
            np.random.shuffle(self.indexes)

# ============================================================================
# MODEL
# ============================================================================
def build_anomaly_classifier():
    """Build simple but effective classifier"""
    
    inputs = layers.Input(shape=(CONFIG['feature_dim'],), name='input')
    
    x = inputs
    
    # Progressive feature compression with residual-like connections
    for i, dim in enumerate(CONFIG['hidden_dims']):
        x = layers.Dense(
            dim,
            kernel_initializer=keras.initializers.HeNormal(),
            kernel_regularizer=regularizers.l2(CONFIG['l2_reg']),
            name=f'dense_{i}'
        )(x)
        x = layers.BatchNormalization(name=f'bn_{i}')(x)
        x = layers.Activation('relu', name=f'relu_{i}')(x)
        x = layers.Dropout(CONFIG['dropout_rate'], name=f'dropout_{i}')(x)
    
    # Binary classification output
    outputs = layers.Dense(
        1,
        activation='sigmoid',
        kernel_initializer=keras.initializers.GlorotUniform(),
        name='output'
    )(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name='movinet_classifier')
    return model

# ============================================================================
# CUSTOM LOSS WITH MARGIN
# ============================================================================
class AnomalyLoss(keras.losses.Loss):
    """Binary crossentropy + margin-based ranking loss"""
    
    def __init__(self):
        super().__init__()
        self.bce = keras.losses.BinaryCrossentropy()
        self.margin = CONFIG['margin']
        self.bce_weight = CONFIG['bce_weight']
        self.margin_weight = CONFIG['margin_weight']
    
    def call(self, y_true, y_pred):
        # Standard BCE
        bce_loss = self.bce(y_true, y_pred)
        
        # Separate predictions
        y_pred = tf.squeeze(y_pred)
        y_true = tf.cast(y_true, tf.float32)
        
        anomaly_mask = tf.greater(y_true, 0.5)
        normal_mask = tf.logical_not(anomaly_mask)
        
        anomaly_scores = tf.boolean_mask(y_pred, anomaly_mask)
        normal_scores = tf.boolean_mask(y_pred, normal_mask)
        
        # Margin loss: ensure anomaly scores > normal scores + margin
        def compute_margin():
            anom_mean = tf.reduce_mean(anomaly_scores)
            norm_mean = tf.reduce_mean(normal_scores)
            return tf.maximum(0.0, self.margin - (anom_mean - norm_mean))
        margin_loss = tf.cond(
            tf.logical_and(tf.size(anomaly_scores) > 0, tf.size(normal_scores) > 0),
            compute_margin,
            lambda: tf.constant(0.0)
        )
        
        total_loss = self.bce_weight * bce_loss + self.margin_weight * margin_loss
        return total_loss

# ============================================================================
# TRAINER
# ============================================================================
class Trainer:
    def __init__(self):
        self.model = build_anomaly_classifier()
        self.loss_fn = AnomalyLoss()
        self.optimizer = keras.optimizers.Adam(CONFIG['learning_rate'])
        
        self.best_auc = 0.0
        self.patience_counter = 0
        self.history = {
            'train_loss': [],
            'val_loss': [],
            'val_auc': [],
            'separation': []
        }
    
    @tf.function
    def train_step(self, x, y):
        with tf.GradientTape() as tape:
            predictions = self.model(x, training=True)
            loss = self.loss_fn(y, predictions)
        
        gradients = tape.gradient(loss, self.model.trainable_variables)
        self.optimizer.apply_gradients(zip(gradients, self.model.trainable_variables))
        
        return loss
    
    def evaluate(self, data_gen):
        all_scores = []
        all_labels = []
        total_loss = 0.0
        
        for i in range(len(data_gen)):
            x, y = data_gen[i]
            predictions = self.model(x, training=False)
            loss = self.loss_fn(y, predictions)
            
            all_scores.extend(predictions.numpy().squeeze())
            all_labels.extend(y)
            total_loss += loss.numpy()
        
        all_scores = np.array(all_scores)
        all_labels = np.array(all_labels)
        
        # Metrics
        auc = roc_auc_score(all_labels, all_scores) if len(np.unique(all_labels)) > 1 else 0.5
        avg_loss = total_loss / len(data_gen)
        
        # Separation
        normal_scores = all_scores[all_labels == 0]
        anomaly_scores = all_scores[all_labels == 1]
        separation = np.mean(anomaly_scores) - np.mean(normal_scores)
        
        return auc, avg_loss, all_scores, all_labels, separation
    
    def train(self, train_gen, val_gen):
        print("\n" + "="*70)
        print("MOVINET ANOMALY DETECTION TRAINING")
        print("="*70)
        
        # Build model
        dummy = np.zeros((1, CONFIG['feature_dim']), dtype=np.float32)
        _ = self.model(dummy)
        
        print(f"\nParameters: {self.model.count_params():,}")
        self.model.summary()
        
        for epoch in range(1, CONFIG['num_epochs'] + 1):
            # Training
            epoch_loss = []
            pbar = tqdm(range(len(train_gen)), desc=f'Epoch {epoch}/{CONFIG["num_epochs"]}')
            
            for batch_idx in pbar:
                x, y = train_gen[batch_idx]
                loss = self.train_step(x, y)
                epoch_loss.append(float(loss.numpy()))
                pbar.set_postfix({'loss': f'{loss.numpy():.4f}'})
            
            avg_train_loss = np.mean(epoch_loss)
            
            # Validation
            val_auc, val_loss, val_scores, val_labels, separation = self.evaluate(val_gen)
            
            # Store history
            self.history['train_loss'].append(float(avg_train_loss))
            self.history['val_loss'].append(float(val_loss))
            self.history['val_auc'].append(float(val_auc))
            self.history['separation'].append(float(separation))
            
            print(f"\nEpoch {epoch:03d} - Train Loss: {avg_train_loss:.4f} | "
                  f"Val AUC: {val_auc:.4f} | Val Loss: {val_loss:.4f} | Sep: {separation:.4f}")
            
            # Detailed metrics every 10 epochs
            if epoch % 10 == 0:
                self._print_metrics(val_scores, val_labels)
            
            # Save best model
            if val_auc > self.best_auc + CONFIG['min_delta']:
                self.best_auc = val_auc
                self.model.save_weights(CONFIG['model_path'])
                self.patience_counter = 0
                print(f"✅ New best! AUC: {val_auc:.4f}")
            else:
                self.patience_counter += 1
                print(f"Patience: {self.patience_counter}/{CONFIG['patience']}")
            
            # Early stopping
            if self.patience_counter >= CONFIG['patience']:
                print(f"\n🛑 Early stopping at epoch {epoch}")
                break
        
        # Save history
        with open(CONFIG['log_file'], 'w') as f:
            json.dump(self.history, f, indent=2)
        
        print("\n" + "="*70)
        print(f"🎯 Best AUC: {self.best_auc:.4f}")
        print("="*70)
    
    def _print_metrics(self, scores, labels):
        normal = scores[labels == 0]
        anomaly = scores[labels == 1]
        
        print(f"\n📊 Normal:  {np.mean(normal):.4f} ± {np.std(normal):.4f} "
              f"[{np.min(normal):.4f}, {np.max(normal):.4f}]")
        print(f"📊 Anomaly: {np.mean(anomaly):.4f} ± {np.std(anomaly):.4f} "
              f"[{np.min(anomaly):.4f}, {np.max(anomaly):.4f}]")
        print(f"📊 Separation: {np.mean(anomaly) - np.mean(normal):.4f}")
        
        preds = (scores > 0.5).astype(int)
        p, r, f1, _ = precision_recall_fscore_support(labels, preds, average='binary', zero_division=0)
        cm = confusion_matrix(labels, preds)
        
        print(f"📊 P={p:.3f}, R={r:.3f}, F1={f1:.3f}")
        print(f"📊 Confusion Matrix:\n{cm}")

# ============================================================================
# MAIN
# ============================================================================
def main():
    print("Loading MoViNet features...")
    
    # Check if feature directory exists
    if not os.path.exists(CONFIG['data_path']):
        print(f"\n❌ Feature directory not found: {CONFIG['data_path']}")
        print("Please run: python extract_movinet_features.py --video_dir <your_video_dir>")
        return
    
    # Load feature files
    feature_dir = CONFIG['data_path']
    all_files = glob.glob(os.path.join(feature_dir, '**', '*.npy'), recursive=True)
    
    if not all_files:
        print(f"\n❌ No .npy files found in {CONFIG['data_path']}")
        print("Please extract features first using extract_movinet_features.py")
        return
    
    labels = np.array([0 if 'Normal' in f or 'normal' in f else 1 for f in all_files])
    
    print(f"Total: {len(all_files)} (Normal: {np.sum(labels==0)}, Anomaly: {np.sum(labels==1)})")
    
    # Split data
    train_files, val_files = train_test_split(
        all_files, test_size=0.25, random_state=42, stratify=labels
    )
    
    train_labels = np.array([0 if 'Normal' in f or 'normal' in f else 1 for f in train_files])
    val_labels = np.array([0 if 'Normal' in f or 'normal' in f else 1 for f in val_files])
    
    print(f"Train: {len(train_files)} (N={np.sum(train_labels==0)}, A={np.sum(train_labels==1)})")
    print(f"Val:   {len(val_files)} (N={np.sum(val_labels==0)}, A={np.sum(val_labels==1)})")
    
    # Create generators
    train_gen = FeatureDataGenerator(train_files, CONFIG['batch_size'], shuffle=True)
    val_gen = FeatureDataGenerator(val_files, CONFIG['batch_size'], shuffle=False)
    
    # Train
    trainer = Trainer()
    trainer.train(train_gen, val_gen)
    
    print(f"\n✅ Training complete!")
    print(f"Model: {CONFIG['model_path']}")
    print(f"Log: {CONFIG['log_file']}")

if __name__ == '__main__':
    main()
