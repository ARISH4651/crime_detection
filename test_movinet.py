"""
Test MoViNet Anomaly Detector on individual videos or features
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, regularizers
import numpy as np
import os
import sys

CONFIG = {
    'data_path': r'movinet_features',
    'feature_dim': 600,
    'hidden_dims': [256, 128, 64],
    'dropout_rate': 0.4,
    'l2_reg': 1e-4,
    'model_path': 'movinet_anomaly_detector.weights.h5',
}

def build_anomaly_classifier():
    """Build model (same as training)"""
    inputs = layers.Input(shape=(CONFIG['feature_dim'],), name='input')
    x = inputs
    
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
    
    outputs = layers.Dense(1, activation='sigmoid', kernel_initializer=keras.initializers.GlorotUniform(), name='output')(x)
    
    model = keras.Model(inputs=inputs, outputs=outputs, name='movinet_classifier')
    return model

def test_feature(feature_path):
    """Test a single .npy feature file"""
    
    print("\n" + "="*70)
    print("MOVINET ANOMALY DETECTION TEST")
    print("="*70)
    
    # Load model
    print("\nLoading model...")
    model = build_anomaly_classifier()
    dummy = np.zeros((1, CONFIG['feature_dim']), dtype=np.float32)
    _ = model(dummy)
    
    if not os.path.exists(CONFIG['model_path']):
        print(f"❌ Model not found: {CONFIG['model_path']}")
        print("Please train the model first using: python train_movinet_clean.py")
        return
    
    model.load_weights(CONFIG['model_path'])
    print(f"✅ Model loaded from {CONFIG['model_path']}")
    
    # Load features
    print(f"\nLoading features from: {feature_path}")
    if not os.path.exists(feature_path):
        print(f"❌ Feature file not found: {feature_path}")
        return
    features = np.load(feature_path).astype(np.float32)

    if features.shape[0] != CONFIG['feature_dim']:
        print(f"❌ Unexpected feature dimension: {features.shape}")
        print(f"Expected: ({CONFIG['feature_dim']},)")
        return

    features = np.expand_dims(features, axis=0)  # Add batch dimension

    # Predict
    print("\n🔍 Running inference...")
    score = model(features, training=False).numpy()[0][0]

    # Display results
    print("\n" + "="*70)
    print("RESULTS")
    print("="*70)
    print(f"File: {os.path.basename(feature_path)}")
    print(f"Anomaly Score: {score:.4f}")
    print(f"Prediction: {'🚨 ANOMALY' if score > 0.5 else '✅ NORMAL'}")
    print(f"Confidence: {abs(score - 0.5) * 200:.1f}%")
    print("="*70)
    
    # Score bar visualization
    bar_length = 50
    filled = int(score * bar_length)
    bar = "█" * filled + "░" * (bar_length - filled)
    print(f"\n0.0 |{bar}| 1.0")
    print(f"    Normal {'':>20} Anomaly")
    print()

def batch_test(feature_dir):
    """Test all features in a directory"""
    
    print("\n" + "="*70)
    print("BATCH TESTING")
    print("="*70)
    
    # Load model
    model = build_anomaly_classifier()
    dummy = np.zeros((1, CONFIG['feature_dim']), dtype=np.float32)
    _ = model(dummy)
    
    if not os.path.exists(CONFIG['model_path']):
        print(f"❌ Model not found: {CONFIG['model_path']}")
        return
    
    model.load_weights(CONFIG['model_path'])
    print(f"✅ Model loaded\n")
    
    # Get all feature files
    feature_files = [f for f in os.listdir(feature_dir) if f.endswith('.npy')]
    
    if not feature_files:
        print(f"❌ No .npy files found in {feature_dir}")
        return
    
    print(f"Testing {len(feature_files)} files...\n")
    
    results = []
    for fname in sorted(feature_files):
        fpath = os.path.join(feature_dir, fname)
        features = np.load(fpath).astype(np.float32)
        features = np.expand_dims(features, axis=0)
        
        score = model(features, training=False).numpy()[0][0]
        label = "Normal" if "Normal" in fname or "normal" in fname else "Anomaly"
        predicted = "Anomaly" if score > 0.5 else "Normal"
        correct = "✅" if label == predicted else "❌"
        
        results.append({
            'file': fname,
            'label': label,
            'score': score,
            'predicted': predicted,
            'correct': correct
        })
        
        print(f"{correct} {fname:40s} | True: {label:8s} | Score: {score:.4f} | Pred: {predicted}")
    
    # Summary
    correct_count = sum(1 for r in results if r['correct'] == '✅')
    accuracy = correct_count / len(results) * 100
    
    normal_results = [r for r in results if r['label'] == 'Normal']
    anomaly_results = [r for r in results if r['label'] == 'Anomaly']
    
    print("\n" + "="*70)
    print("SUMMARY")
    print("="*70)
    print(f"Total files: {len(results)}")
    print(f"Accuracy: {accuracy:.1f}% ({correct_count}/{len(results)})")
    
    if normal_results:
        normal_scores = [r['score'] for r in normal_results]
        print(f"\nNormal videos ({len(normal_results)}):")
        print(f"  Mean score: {np.mean(normal_scores):.4f}")
        print(f"  Std: {np.std(normal_scores):.4f}")
        print(f"  Range: [{np.min(normal_scores):.4f}, {np.max(normal_scores):.4f}]")
    
    if anomaly_results:
        anomaly_scores = [r['score'] for r in anomaly_results]
        print(f"\nAnomaly videos ({len(anomaly_results)}):")
        print(f"  Mean score: {np.mean(anomaly_scores):.4f}")
        print(f"  Std: {np.std(anomaly_scores):.4f}")
        print(f"  Range: [{np.min(anomaly_scores):.4f}, {np.max(anomaly_scores):.4f}]")
    
    if normal_results and anomaly_results:
        separation = np.mean(anomaly_scores) - np.mean(normal_scores)
        print(f"\nScore separation: {separation:.4f}")
    
    print("="*70)

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("\nUsage:")
        print("  Test single file:")
        print("    python test_movinet.py <feature_file.npy>")
        print("\n  Test all files in directory:")
        print("    python test_movinet.py --batch <feature_directory>")
        print("\nExample:")
        print("    python test_movinet.py movinet_features/Abuse_001.npy")
        print("    python test_movinet.py --batch movinet_features")
    elif sys.argv[1] == '--batch':
        if len(sys.argv) < 3:
            print("❌ Please specify feature directory")
        else:
            batch_test(sys.argv[2])
    else:
        test_feature(sys.argv[1])
