"""
Training Script for CNN-BiLSTM-Attention Model
This module handles model training with callbacks and visualization.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import tensorflow as tf
from tensorflow.keras.callbacks import (
    EarlyStopping, 
    ModelCheckpoint, 
    ReduceLROnPlateau,
    TensorBoard
)

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from models.cnn_bilstm_attention import create_model
from utils.data_preprocessing import preprocess_data

# Set style for plots
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)

# Set random seeds for reproducibility
np.random.seed(42)
tf.random.set_seed(42)


def plot_training_history(history, save_path='results/training_history.png'):
    """
    Plot training and validation accuracy and loss curves.
    
    Args:
        history: Training history object from model.fit()
        save_path (str): Path to save the plot
    """
    print("\n" + "="*60)
    print("PLOTTING TRAINING HISTORY")
    print("="*60)
    
    # Create figure with subplots
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Model Training History', fontsize=16, fontweight='bold')
    
    # Plot training & validation accuracy
    axes[0, 0].plot(history.history['accuracy'], label='Train Accuracy', linewidth=2)
    axes[0, 0].plot(history.history['val_accuracy'], label='Val Accuracy', linewidth=2)
    axes[0, 0].set_title('Model Accuracy', fontsize=12, fontweight='bold')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Accuracy')
    axes[0, 0].legend(loc='lower right')
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot training & validation loss
    axes[0, 1].plot(history.history['loss'], label='Train Loss', linewidth=2)
    axes[0, 1].plot(history.history['val_loss'], label='Val Loss', linewidth=2)
    axes[0, 1].set_title('Model Loss', fontsize=12, fontweight='bold')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Loss')
    axes[0, 1].legend(loc='upper right')
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot precision
    if 'precision' in history.history:
        axes[1, 0].plot(history.history['precision'], label='Train Precision', linewidth=2)
        axes[1, 0].plot(history.history['val_precision'], label='Val Precision', linewidth=2)
        axes[1, 0].set_title('Model Precision', fontsize=12, fontweight='bold')
        axes[1, 0].set_xlabel('Epoch')
        axes[1, 0].set_ylabel('Precision')
        axes[1, 0].legend(loc='lower right')
        axes[1, 0].grid(True, alpha=0.3)
    
    # Plot recall
    if 'recall' in history.history:
        axes[1, 1].plot(history.history['recall'], label='Train Recall', linewidth=2)
        axes[1, 1].plot(history.history['val_recall'], label='Val Recall', linewidth=2)
        axes[1, 1].set_title('Model Recall', fontsize=12, fontweight='bold')
        axes[1, 1].set_xlabel('Epoch')
        axes[1, 1].set_ylabel('Recall')
        axes[1, 1].legend(loc='lower right')
        axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Training history plot saved to: {save_path}")
    
    # Show plot
    plt.show()
    plt.close()


def create_callbacks(model_save_path='models/best_model.h5'):
    """
    Create training callbacks for model optimization.
    
    Args:
        model_save_path (str): Path to save the best model
        
    Returns:
        list: List of callback objects
    """
    print("\n" + "="*60)
    print("CREATING TRAINING CALLBACKS")
    print("="*60)
    
    # Create directory for model if it doesn't exist
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    # Early Stopping - stop training when validation loss stops improving
    early_stopping = EarlyStopping(
        monitor='val_loss',
        patience=10,
        verbose=1,
        mode='min',
        restore_best_weights=True
    )
    print("✓ EarlyStopping: patience=10, monitor=val_loss")
    
    # Model Checkpoint - save the best model
    model_checkpoint = ModelCheckpoint(
        filepath=model_save_path,
        monitor='val_accuracy',
        verbose=1,
        save_best_only=True,
        mode='max'
    )
    print(f"✓ ModelCheckpoint: saving to {model_save_path}")
    
    # Reduce Learning Rate on Plateau - reduce LR when learning plateaus
    reduce_lr = ReduceLROnPlateau(
        monitor='val_loss',
        factor=0.5,
        patience=5,
        verbose=1,
        mode='min',
        min_lr=1e-7
    )
    print("✓ ReduceLROnPlateau: factor=0.5, patience=5")
    
    # TensorBoard - for visualization
    log_dir = f"logs/fit/{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    tensorboard = TensorBoard(
        log_dir=log_dir,
        histogram_freq=1,
        write_graph=True
    )
    print(f"✓ TensorBoard: logs saved to {log_dir}")
    
    callbacks = [early_stopping, model_checkpoint, reduce_lr, tensorboard]
    
    print("="*60)
    return callbacks


def train_model(X_train, y_train, X_test, y_test, 
                epochs=50, batch_size=64, 
                validation_split=0.2,
                learning_rate=0.001):
    """
    Train the CNN-BiLSTM-Attention model.
    
    Args:
        X_train: Training data (samples, time_steps, channels)
        y_train: Training labels (samples, num_classes)
        X_test: Test data
        y_test: Test labels
        epochs (int): Number of training epochs
        batch_size (int): Batch size for training
        validation_split (float): Proportion of training data for validation
        learning_rate (float): Initial learning rate
        
    Returns:
        tuple: (trained_model, training_history)
    """
    print("\n" + "="*60)
    print("STARTING MODEL TRAINING")
    print("="*60)
    
    # Get input shape
    input_shape = (X_train.shape[1], X_train.shape[2])
    num_classes = y_train.shape[1]
    
    print(f"Input shape: {input_shape}")
    print(f"Number of classes: {num_classes}")
    print(f"Training samples: {X_train.shape[0]}")
    print(f"Test samples: {X_test.shape[0]}")
    print(f"Epochs: {epochs}")
    print(f"Batch size: {batch_size}")
    print(f"Validation split: {validation_split}")
    print(f"Learning rate: {learning_rate}")
    
    # Create model
    print("\n" + "="*60)
    model = create_model(
        input_shape=input_shape,
        num_classes=num_classes,
        learning_rate=learning_rate
    )
    
    # Create callbacks
    callbacks = create_callbacks(model_save_path='models/best_model.h5')
    
    # Train model
    print("\n" + "="*60)
    print("TRAINING IN PROGRESS...")
    print("="*60 + "\n")
    
    history = model.fit(
        X_train, y_train,
        validation_split=validation_split,
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    print("\n" + "="*60)
    print("TRAINING COMPLETED!")
    print("="*60)
    
    # Plot training history
    plot_training_history(history, save_path='results/training_history.png')
    
    # Print final metrics
    print("\n" + "="*60)
    print("FINAL TRAINING METRICS")
    print("="*60)
    
    final_train_acc = history.history['accuracy'][-1]
    final_val_acc = history.history['val_accuracy'][-1]
    final_train_loss = history.history['loss'][-1]
    final_val_loss = history.history['val_loss'][-1]
    
    print(f"Final Training Accuracy: {final_train_acc:.4f}")
    print(f"Final Validation Accuracy: {final_val_acc:.4f}")
    print(f"Final Training Loss: {final_train_loss:.4f}")
    print(f"Final Validation Loss: {final_val_loss:.4f}")
    
    if 'precision' in history.history:
        final_precision = history.history['val_precision'][-1]
        final_recall = history.history['val_recall'][-1]
        print(f"Final Validation Precision: {final_precision:.4f}")
        print(f"Final Validation Recall: {final_recall:.4f}")
    
    print("="*60 + "\n")
    
    return model, history


if __name__ == "__main__":
    # Training configuration
    DATA_DIR = "/Users/tharun/Desktop/chb_mit_eplipesy/chb-mit-scalp-eeg-database-1.0.0"
    EPOCHS = 50
    BATCH_SIZE = 64
    VALIDATION_SPLIT = 0.2
    LEARNING_RATE = 0.001
    
    print("="*60)
    print("EPILEPTIC SEIZURE DETECTION - MODEL TRAINING")
    print("="*60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # Load and preprocess data
    print("\n[1/3] Loading and preprocessing data...")
    X_train, X_test, y_train, y_test = preprocess_data(DATA_DIR)
    
    # Train model
    print("\n[2/3] Training model...")
    model, history = train_model(
        X_train, y_train,
        X_test, y_test,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        validation_split=VALIDATION_SPLIT,
        learning_rate=LEARNING_RATE
    )
    
    # Save training history
    print("\n[3/3] Saving training history...")
    history_path = 'results/training_history.npy'
    os.makedirs(os.path.dirname(history_path), exist_ok=True)
    np.save(history_path, history.history)
    print(f"Training history saved to: {history_path}")
    
    print("\n" + "="*60)
    print("ALL TRAINING TASKS COMPLETED SUCCESSFULLY!")
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
