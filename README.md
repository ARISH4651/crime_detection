# Crime Detection using MoViNet

This project implements a video anomaly detection system designed to identify abnormal activities in surveillance footage. It utilizes MoViNet (Mobile Video Networks) for efficient feature extraction and a custom binary classifier to distinguish between normal and anomalous events.

## Project Overview

The system replaces computationally heavy feature extractors with MoViNet, reducing resource requirements while maintaining accuracy. The pipeline consists of two primary stages:

1.  **Feature Extraction**: Converts raw video frames into feature vectors using a pre-trained MoViNet model.
2.  **Anomaly Classification**: Trains a custom deep learning model to classify features as either "Normal" or "Anomaly".

## Architecture

The solution follows a modular architecture:

*   **Input**: Raw video files or directories of image frames.
*   **Backbone**: MoViNet-A2 (pre-trained on Kinetics-600) extracts high-level semantic features from video clips.
*   **Classifier**: A custom neural network with the following structure:
    *   Input Layer (600 dimensions)
    *   Dense Layers (256, 128, 64 units) with Batch Normalization and ReLU activation
    *   Dropout layers for regularization
    *   Output Layer (Sigmoid activation) for binary classification
*   **Loss Function**: A hybrid loss combining Binary Cross-Entropy and a Margin-based ranking loss to maximize the separation between normal and anomaly scores.

## Features

*   **Efficient Feature Extraction**: Leverages TensorFlow Hub's MoViNet for optimized inference.
*   **Custom Training Loop**: Includes a dedicated trainer with validation metrics, early stopping, and history logging.
*   **Robust Metrics**: Tracks AUC (Area Under Curve), Precision, Recall, F1-Score, and class separation during training.
*   **Reproducibility**: Uses seeded random number generators to ensure consistent results.

## Tech Stack

*   **Language**: Python 3.x
*   **Deep Learning**: TensorFlow 2.x, Keras
*   **Computer Vision**: OpenCV
*   **Data Processing**: NumPy, Scikit-learn
*   **Utilities**: TQDM

## Installation

1.  Clone the repository:
    ```bash
    git clone https://github.com/ARISH4651/crime_detection.git
    cd crime_detection
    ```

2.  Install dependencies:
    ```bash
    pip install -r requirements.txt
    pip install opencv-python scikit-learn tqdm tensorflow_hub
    ```

# Folder Structure:

├── extract_frames.py            # Utility to extract frames from videos

├── extract_movinet_features.py  # Main script to generate feature vectors

├── train_movinet_clean.py       # Trains the anomaly detection classifier

├── test_movinet.py              # Runs inference on features

├── requirements.txt             # Python dependencies

└── .gitignore
