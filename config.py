"""
Configuration file for epileptic seizure detection project.
Contains all hyperparameters and settings in one place.
"""

import os

# ====================================================================
# PROJECT PATHS
# ====================================================================
PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(PROJECT_ROOT, "chb-mit-scalp-eeg-database-1.0.0")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "results")
LOGS_DIR = os.path.join(PROJECT_ROOT, "logs")

# ====================================================================
# DATA PREPROCESSING PARAMETERS
# ====================================================================
# EEG Segmentation
SEGMENT_LENGTH = 256        # Number of samples per segment (1 second at 256 Hz)
SEGMENT_OVERLAP = 128       # Overlap between consecutive segments

# Data Split
TEST_SIZE = 0.2            # Proportion of data for testing
VALIDATION_SPLIT = 0.2     # Proportion of training data for validation
RANDOM_STATE = 42          # Random seed for reproducibility

# Class Balancing
BALANCE_RATIO = 3          # Ratio of non-seizure to seizure samples (3:1)

# Subjects to Load
SUBJECTS = ['chb01', 'chb02', 'chb03']  # Add more subjects as needed
MAX_FILES_PER_SUBJECT = 10  # Limit files per subject for faster testing

# ====================================================================
# MODEL ARCHITECTURE PARAMETERS
# ====================================================================
# CNN Layers
CNN_FILTERS = [64, 128, 256]        # Number of filters for each CNN block
CNN_KERNEL_SIZES = [5, 5, 3]        # Kernel sizes for each CNN block
CNN_POOL_SIZES = [2, 2, 2]          # Pooling sizes for each CNN block
CNN_DROPOUT_RATES = [0.3, 0.3, 0.4] # Dropout rates for each CNN block

# BiLSTM Layer
LSTM_UNITS = 128                    # Number of LSTM units
LSTM_DROPOUT = 0.3                  # LSTM dropout rate
LSTM_RECURRENT_DROPOUT = 0.2        # LSTM recurrent dropout rate

# Dense Layers
DENSE_UNITS = 64                    # Number of units in dense layer
DENSE_DROPOUT = 0.5                 # Dropout rate for dense layer

# Output
NUM_CLASSES = 2                     # Binary classification (seizure/non-seizure)

# ====================================================================
# TRAINING PARAMETERS
# ====================================================================
# Training Configuration
EPOCHS = 50                         # Number of training epochs
BATCH_SIZE = 64                     # Batch size for training
LEARNING_RATE = 0.001              # Initial learning rate

# Optimizer
OPTIMIZER = 'adam'                  # Optimizer type

# Loss Function
LOSS_FUNCTION = 'categorical_crossentropy'

# Metrics
METRICS = ['accuracy', 'precision', 'recall']

# ====================================================================
# CALLBACK PARAMETERS
# ====================================================================
# Early Stopping
EARLY_STOPPING_MONITOR = 'val_loss'
EARLY_STOPPING_PATIENCE = 10
EARLY_STOPPING_MODE = 'min'

# Model Checkpoint
MODEL_CHECKPOINT_MONITOR = 'val_accuracy'
MODEL_CHECKPOINT_MODE = 'max'
MODEL_SAVE_PATH = os.path.join(MODELS_DIR, 'best_model.h5')

# Reduce LR on Plateau
REDUCE_LR_MONITOR = 'val_loss'
REDUCE_LR_FACTOR = 0.5
REDUCE_LR_PATIENCE = 5
REDUCE_LR_MIN_LR = 1e-7
REDUCE_LR_MODE = 'min'

# TensorBoard
TENSORBOARD_LOG_DIR = os.path.join(LOGS_DIR, 'fit')
TENSORBOARD_HISTOGRAM_FREQ = 1

# ====================================================================
# VISUALIZATION PARAMETERS
# ====================================================================
FIGURE_SIZE = (15, 10)
PLOT_DPI = 300
PLOT_STYLE = 'whitegrid'

# Plot Paths
TRAINING_HISTORY_PLOT = os.path.join(RESULTS_DIR, 'training_history.png')
CONFUSION_MATRIX_PLOT = os.path.join(RESULTS_DIR, 'confusion_matrix.png')
ROC_CURVE_PLOT = os.path.join(RESULTS_DIR, 'roc_curve.png')
METRICS_REPORT_PATH = os.path.join(RESULTS_DIR, 'metrics_report.txt')

# ====================================================================
# SYSTEM PARAMETERS
# ====================================================================
# GPU Configuration
ENABLE_GPU = True
GPU_MEMORY_GROWTH = True

# Logging
TF_LOG_LEVEL = '2'  # 0=DEBUG, 1=INFO, 2=WARNING, 3=ERROR

# Random Seeds
NUMPY_SEED = 42
TF_SEED = 42

# ====================================================================
# HELPER FUNCTIONS
# ====================================================================
def create_directories():
    """Create necessary directories if they don't exist."""
    directories = [MODELS_DIR, RESULTS_DIR, LOGS_DIR]
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
    print("✓ Project directories created/verified")


def get_model_summary():
    """Get summary of model configuration."""
    summary = f"""
    Model Configuration:
    -------------------
    CNN Filters: {CNN_FILTERS}
    CNN Kernel Sizes: {CNN_KERNEL_SIZES}
    LSTM Units: {LSTM_UNITS}
    Dense Units: {DENSE_UNITS}
    
    Training Configuration:
    ----------------------
    Epochs: {EPOCHS}
    Batch Size: {BATCH_SIZE}
    Learning Rate: {LEARNING_RATE}
    """
    return summary


if __name__ == "__main__":
    # Display configuration
    print("="*60)
    print("PROJECT CONFIGURATION")
    print("="*60)
    print(f"\nData Directory: {DATA_DIR}")
    print(f"Models Directory: {MODELS_DIR}")
    print(f"Results Directory: {RESULTS_DIR}")
    print(f"Logs Directory: {LOGS_DIR}")
    print(get_model_summary())
    print("="*60)
    
    # Create directories
    create_directories()
