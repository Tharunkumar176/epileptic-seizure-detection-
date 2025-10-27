# Epileptic Seizure Detection using Deep Learning

A comprehensive deep learning pipeline for detecting epileptic seizures from EEG signals using the CHB-MIT Scalp EEG Database. This project implements a hybrid CNN-BiLSTM-Attention architecture to achieve high accuracy in seizure classification.

## 🎯 Project Overview

This project combines three powerful deep learning techniques:
- **Convolutional Neural Networks (CNN)** for spatial feature extraction from EEG signals
- **Bidirectional LSTM (BiLSTM)** for capturing temporal dependencies
- **Attention Mechanism** for focusing on the most informative time segments

**Target Accuracy:** ~97%

## 📊 Dataset

The project uses the **CHB-MIT Scalp EEG Database** from PhysioNet, which contains:
- EEG recordings from 24 pediatric patients with intractable seizures
- 23 EEG channels sampled at 256 Hz
- Annotated seizure events for supervised learning

## 🏗️ Project Structure

```
chb_mit_eplipesy/
├── main.py                          # Main pipeline orchestrator
├── train.py                         # Model training script
├── evaluate.py                      # Model evaluation script
├── requirements.txt                 # Python dependencies
├── README.md                        # This file
│
├── utils/                           # Utility modules
│   ├── data_preprocessing.py        # Data loading and preprocessing
│   └── attention_layer.py           # Custom Attention layer
│
├── models/                          # Model architecture and saved models
│   ├── cnn_bilstm_attention.py      # Hybrid model definition
│   └── best_model.h5                # Trained model (generated)
│
├── results/                         # Evaluation results (generated)
│   ├── confusion_matrix.png
│   ├── roc_curve.png
│   ├── training_history.png
│   ├── metrics_report.txt
│   └── training_history.npy
│
└── logs/                            # TensorBoard logs (generated)
    └── fit/
```

## 🚀 Installation

### 1. Clone or Navigate to Project Directory

```bash
cd /Users/tharun/Desktop/chb_mit_eplipesy
```

### 2. Create Virtual Environment

```bash
python -m venv env
```

### 3. Activate Virtual Environment

**macOS/Linux:**
```bash
source env/bin/activate
```

**Windows:**
```bash
env\Scripts\activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

## 📦 Model Architecture

### Hybrid CNN-BiLSTM-Attention Model

```
Input (256 timesteps × 23 channels)
    ↓
[CNN Block 1]
    Conv1D(64 filters, kernel=5)
    BatchNormalization
    ReLU Activation
    MaxPooling1D(pool_size=2)
    Dropout(0.3)
    ↓
[CNN Block 2]
    Conv1D(128 filters, kernel=5)
    BatchNormalization
    ReLU Activation
    MaxPooling1D(pool_size=2)
    Dropout(0.3)
    ↓
[CNN Block 3]
    Conv1D(256 filters, kernel=3)
    BatchNormalization
    ReLU Activation
    MaxPooling1D(pool_size=2)
    Dropout(0.4)
    ↓
[BiLSTM Layer]
    Bidirectional LSTM(128 units)
    Return sequences enabled
    Dropout(0.3)
    Recurrent Dropout(0.2)
    ↓
[Attention Layer]
    Custom attention mechanism
    Focus on important time segments
    ↓
[Dense Layers]
    Dense(64, activation='relu')
    BatchNormalization
    Dropout(0.5)
    ↓
[Output Layer]
    Dense(2, activation='softmax')
    ↓
Output (Seizure / Non-Seizure)
```

### Key Features:
- **Batch Normalization** for stable training
- **Dropout layers** to prevent overfitting
- **Adam optimizer** with adaptive learning rate
- **ReduceLROnPlateau** callback for learning rate scheduling
- **EarlyStopping** to prevent overtraining
- **ModelCheckpoint** to save the best model

## 🎮 Usage

### Run Complete Pipeline

```bash
python main.py --data_dir ./chb-mit-scalp-eeg-database-1.0.0
```

### Run with Custom Hyperparameters

```bash
python main.py \
    --data_dir ./chb-mit-scalp-eeg-database-1.0.0 \
    --epochs 100 \
    --batch_size 32 \
    --learning_rate 0.0005
```

### Train Model Only

```bash
python train.py
```

### Evaluate Existing Model

```bash
python main.py --data_dir ./chb-mit-scalp-eeg-database-1.0.0 --skip_training
```

### Evaluate Only

```bash
python evaluate.py
```

## 📈 Training

The training process includes:

- **Epochs:** 50 (default, configurable)
- **Batch Size:** 64
- **Validation Split:** 20%
- **Learning Rate:** 0.001 (with adaptive reduction)

### Callbacks:
1. **EarlyStopping:** Stops training when validation loss plateaus (patience=10)
2. **ModelCheckpoint:** Saves the best model based on validation accuracy
3. **ReduceLROnPlateau:** Reduces learning rate by 50% when validation loss plateaus (patience=5)
4. **TensorBoard:** Logs training metrics for visualization

### Visualization:
After training, the following plots are generated:
- Training/Validation Accuracy
- Training/Validation Loss
- Precision curves
- Recall curves

## 📊 Evaluation Metrics

The model is evaluated using:

- **Accuracy:** Overall classification accuracy
- **Precision:** Ratio of true positives to predicted positives
- **Recall (Sensitivity):** Ratio of true positives to actual positives
- **F1-Score:** Harmonic mean of precision and recall
- **ROC AUC:** Area under the ROC curve
- **Confusion Matrix:** Visualization of classification results

All metrics are saved in `results/metrics_report.txt`

## 📁 Output Files

After running the pipeline, the following files are generated:

### Models
- `models/best_model.h5` - Trained model with best validation accuracy

### Results
- `results/confusion_matrix.png` - Confusion matrix heatmap
- `results/roc_curve.png` - ROC curve visualization
- `results/training_history.png` - Training history plots
- `results/metrics_report.txt` - Detailed evaluation metrics
- `results/training_history.npy` - Training history data

### Logs
- `logs/fit/` - TensorBoard logs for training visualization

## 🔧 Data Preprocessing

The preprocessing pipeline includes:

1. **Loading EDF files** using pyedflib
2. **Parsing seizure annotations** from summary files
3. **Segmentation:** Creating overlapping windows (256 samples, 128 overlap)
4. **Class balancing:** Downsampling majority class to handle imbalance
5. **Normalization:** StandardScaler applied to each channel
6. **Stratified splitting:** 80-20 train-test split maintaining class distribution
7. **Label encoding:** Categorical format for binary classification

## 🎯 Key Features

- ✅ Modular, clean code structure
- ✅ GPU support with automatic fallback to CPU
- ✅ Reproducible results with fixed random seeds
- ✅ Comprehensive error handling
- ✅ Detailed logging and progress tracking
- ✅ Visualization of training and evaluation
- ✅ Command-line arguments for flexibility
- ✅ TensorBoard integration for monitoring

## 🛠️ Customization

### Modify Model Architecture

Edit `models/cnn_bilstm_attention.py` to:
- Add/remove CNN layers
- Change filter sizes or counts
- Adjust LSTM units
- Modify dropout rates

### Adjust Preprocessing

Edit `utils/data_preprocessing.py` to:
- Change segment length or overlap
- Modify class balancing ratio
- Add data augmentation
- Change normalization method

### Tune Hyperparameters

Modify in `main.py` or via command-line:
- Learning rate
- Batch size
- Number of epochs
- Validation split ratio

## 📝 Requirements

- Python 3.7+
- TensorFlow 2.10+
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- pyedflib

## 🤝 Contributing

Feel free to:
- Report bugs
- Suggest features
- Submit pull requests
- Improve documentation

## 📚 References

1. CHB-MIT Scalp EEG Database: https://physionet.org/content/chbmit/1.0.0/
2. Shoeb, A. (2009). Application of Machine Learning to Epileptic Seizure Onset Detection and Treatment. PhD Thesis, MIT.
3. Goldberger, A., et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet: Components of a new research resource for complex physiologic signals. Circulation, 101(23), e215-e220.

## 📄 License

This project is for educational and research purposes.

## 👨‍💻 Author

Developed as part of an epileptic seizure detection research project using deep learning.

## 🎓 Acknowledgments

- CHB-MIT Database creators
- PhysioNet for hosting the dataset
- TensorFlow and Keras teams

---

**Note:** Make sure to download the CHB-MIT Scalp EEG Database and update the `data_dir` parameter to point to your dataset location.

For questions or issues, please refer to the code comments or create an issue in the repository.
