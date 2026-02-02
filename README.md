# Video Dataset Preprocessing and Anomaly Detection

A comprehensive deep learning project for video anomaly detection using multiple neural network architectures including ConvLSTM, CNN-LSTM, and contrastive learning approaches.

## Overview

This project implements advanced anomaly detection systems for video data, specifically designed to detect abnormal human behaviors and movements. The system is trained exclusively on normal video samples (7 activity classes) and learns to identify anomalies by detecting deviations from learned normal patterns.

The project uses a multi-model approach with three distinct methodologies:
1. **ConvLSTM Autoencoder** - Unsupervised reconstruction-based anomaly detection
2. **Contrastive Learning (SimCLR)** - Novelty detection via learned embeddings
3. **CNN-LSTM Feature-Based Detection** - Supervised feature learning with distance-based anomaly detection

## Features

### 🎯 Core Capabilities
- **Video Preprocessing Pipeline** - Automated frame extraction and normalization
- **Multi-Model Architecture** - Multiple deep learning models for comparison and ensemble
- **Unsupervised Learning** - Trains only on normal data, no anomaly labels needed
- **Feature-Based Detection** - Learns rich representations for anomaly scoring
- **Comprehensive Evaluation** - ROC-AUC, precision-recall, confusion matrices, and classification reports

### 🔬 Implemented Models

#### 1. ConvLSTM Autoencoder
- Spatio-temporal reconstruction-based anomaly detection
- Captures both spatial and temporal patterns in videos
- Anomalies detected through high reconstruction error

#### 2. Contrastive Learning (SimCLR)
- Self-supervised learning approach
- Creates robust feature embeddings
- Detects novelties via embedding distance metrics

#### 3. CNN-LSTM Models
- **Frame-Level Processing** - Analyzes individual frames with temporal context
- **Sequence-Based Processing** - Global video sequence understanding
- **MobileNetV2** - Lightweight, efficient feature extraction
- **ResNet50** - Deep residual learning for complex patterns

### 📊 Training Strategy
- **7 Normal Activity Classes**: Clapping, Sitting, Walking, and more
- **Supervised Classification** for feature learning
- **Distance-Based Anomaly Detection** using learned features
- **Threshold-Based Classification** for binary anomaly prediction

### 📈 Evaluation Metrics
- Classification accuracy (70-95% expected)
- ROC-AUC scores
- Precision, Recall, and F1-scores
- Confusion matrices
- Precision-Recall curves

## Technologies

### Deep Learning Frameworks
- **PyTorch** - Primary deep learning framework
- **TorchVision** - Computer vision utilities and pre-trained models
- **TorchAudio** - Audio processing capabilities

### Neural Network Architectures
- **ConvLSTM** - Convolutional LSTM for spatio-temporal learning
- **ResNet50** - Residual networks for deep feature extraction
- **MobileNetV2** - Efficient mobile-optimized CNN
- **SimCLR** - Contrastive learning framework

### Data Processing & Analysis
- **NumPy** - Numerical computing and array operations
- **scikit-learn** - Machine learning utilities and metrics
- **Matplotlib** - Data visualization and plotting
- **Seaborn** - Statistical data visualization

### Model Utilities
- **timm** - PyTorch Image Models library
- **tqdm** - Progress bars for training loops
- **pathlib** - File path manipulations
- **Empirical Covariance** - Mahalanobis distance computation

### Development Environment
- **Jupyter Notebooks** - Interactive development and experimentation
- **CUDA** - GPU acceleration support
- **Kaggle** - Dataset hosting and compute resources

## Project Structure

```
video-dataset-preprocessing-and-detection/
├── convlstm-contrastivelearning.ipynb    # ConvLSTM & SimCLR implementations
├── kaggle-1-cnn-lstm-models.ipynb        # CNN-LSTM feature-based detection
├── KAGGLE_1_FIXED.md                     # Documentation and fixes
└── README.md                             # Project documentation
```

## Getting Started

### Prerequisites
```bash
pip install torch torchvision torchaudio
pip install timm scikit-learn tqdm matplotlib seaborn
```

### Usage
1. Load preprocessed video data
2. Train models on normal activity classes
3. Extract features from trained models
4. Fit anomaly detector on normal features
5. Evaluate on test set (normal + abnormal videos)

## Methodology

### Phase 1: Feature Learning (Supervised)
- Train classification models on 7 normal activity classes
- Learn discriminative features for different normal behaviors
- Models learn what "normal" looks like through classification

### Phase 2: Anomaly Detection (Unsupervised)
- Extract features from trained models
- Fit distance-based detector on normal features only
- Classify test samples based on distance from normal distribution
- High distance = Abnormal, Low distance = Normal

## Results

- **Training Accuracy**: 70-95% on 7-class classification
- **Anomaly Detection**: Binary classification (Normal vs Abnormal)
- **Performance Factors**: Model quality, threshold selection, distance metrics, feature discriminability

## License

This project is developed for research and educational purposes.

## Acknowledgments

- Dataset preprocessed from human movement video data
- Implementations based on state-of-the-art deep learning research
- Trained and tested on Kaggle platform
