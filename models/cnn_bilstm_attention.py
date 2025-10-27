"""
CNN-BiLSTM-Attention Model for Epileptic Seizure Detection
This module defines the hybrid deep learning architecture combining:
- CNN layers for spatial feature extraction
- BiLSTM for temporal dependency learning
- Attention mechanism for focusing on important time segments
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.metrics import Precision, Recall
import sys
import os

# Add utils to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.attention_layer import AttentionLayer

# Enable GPU if available
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"GPU(s) available: {len(gpus)}")
    except RuntimeError as e:
        print(e)
else:
    print("No GPU found. Running on CPU.")


def build_cnn_bilstm_attention_model(input_shape, num_classes=2):
    """
    Build the CNN-BiLSTM-Attention model for seizure detection.
    
    Architecture:
    1. Input Layer
    2. CNN Block 1: Conv1D -> BatchNorm -> ReLU -> MaxPooling -> Dropout
    3. CNN Block 2: Conv1D -> BatchNorm -> ReLU -> MaxPooling -> Dropout
    4. CNN Block 3: Conv1D -> BatchNorm -> ReLU -> MaxPooling -> Dropout
    5. Bidirectional LSTM with 128 units
    6. Attention Layer
    7. Dense Layer with 64 units and ReLU
    8. Dropout
    9. Output Layer with Softmax
    
    Args:
        input_shape (tuple): Shape of input data (time_steps, channels)
        num_classes (int): Number of output classes (default: 2)
        
    Returns:
        keras.Model: Compiled model ready for training
    """
    print("="*60)
    print("BUILDING CNN-BiLSTM-ATTENTION MODEL")
    print("="*60)
    
    # Input layer
    inputs = layers.Input(shape=input_shape, name='input_layer')
    print(f"Input shape: {input_shape}")
    
    # ============================================
    # CNN Block 1 - Feature Extraction
    # ============================================
    x = layers.Conv1D(
        filters=64,
        kernel_size=5,
        padding='same',
        name='conv1d_1'
    )(inputs)
    x = layers.BatchNormalization(name='batch_norm_1')(x)
    x = layers.Activation('relu', name='relu_1')(x)
    x = layers.MaxPooling1D(pool_size=2, name='maxpool_1')(x)
    x = layers.Dropout(0.3, name='dropout_1')(x)
    print(f"After CNN Block 1: {x.shape}")
    
    # ============================================
    # CNN Block 2 - Deeper Feature Extraction
    # ============================================
    x = layers.Conv1D(
        filters=128,
        kernel_size=5,
        padding='same',
        name='conv1d_2'
    )(x)
    x = layers.BatchNormalization(name='batch_norm_2')(x)
    x = layers.Activation('relu', name='relu_2')(x)
    x = layers.MaxPooling1D(pool_size=2, name='maxpool_2')(x)
    x = layers.Dropout(0.3, name='dropout_2')(x)
    print(f"After CNN Block 2: {x.shape}")
    
    # ============================================
    # CNN Block 3 - High-level Feature Extraction
    # ============================================
    x = layers.Conv1D(
        filters=256,
        kernel_size=3,
        padding='same',
        name='conv1d_3'
    )(x)
    x = layers.BatchNormalization(name='batch_norm_3')(x)
    x = layers.Activation('relu', name='relu_3')(x)
    x = layers.MaxPooling1D(pool_size=2, name='maxpool_3')(x)
    x = layers.Dropout(0.4, name='dropout_3')(x)
    print(f"After CNN Block 3: {x.shape}")
    
    # ============================================
    # Bidirectional LSTM - Temporal Dependencies
    # ============================================
    x = layers.Bidirectional(
        layers.LSTM(
            units=128,
            return_sequences=True,  # Must return sequences for attention
            dropout=0.3,
            recurrent_dropout=0.2,
            name='lstm'
        ),
        name='bidirectional_lstm'
    )(x)
    print(f"After BiLSTM: {x.shape}")
    
    # ============================================
    # Attention Layer - Focus on Important Segments
    # ============================================
    x = AttentionLayer(name='attention_layer')(x)
    print(f"After Attention: {x.shape}")
    
    # ============================================
    # Dense Layer - Final Feature Processing
    # ============================================
    x = layers.Dense(64, activation='relu', name='dense_1')(x)
    x = layers.BatchNormalization(name='batch_norm_4')(x)
    x = layers.Dropout(0.5, name='dropout_4')(x)
    print(f"After Dense Layer: {x.shape}")
    
    # ============================================
    # Output Layer - Classification
    # ============================================
    outputs = layers.Dense(
        num_classes,
        activation='softmax',
        name='output_layer'
    )(x)
    print(f"Output shape: {outputs.shape}")
    
    # Create model
    model = models.Model(inputs=inputs, outputs=outputs, name='CNN_BiLSTM_Attention')
    
    print("\n" + "="*60)
    print("MODEL ARCHITECTURE SUMMARY")
    print("="*60)
    model.summary()
    
    return model


def compile_model(model, learning_rate=0.001):
    """
    Compile the model with optimizer, loss function, and metrics.
    
    Args:
        model (keras.Model): Model to compile
        learning_rate (float): Learning rate for Adam optimizer
        
    Returns:
        keras.Model: Compiled model
    """
    print("\n" + "="*60)
    print("COMPILING MODEL")
    print("="*60)
    
    # Define optimizer
    optimizer = Adam(learning_rate=learning_rate)
    
    # Define metrics
    metrics = [
        'accuracy',
        Precision(name='precision'),
        Recall(name='recall')
    ]
    
    # Compile model
    model.compile(
        optimizer=optimizer,
        loss='categorical_crossentropy',
        metrics=metrics
    )
    
    print(f"Optimizer: Adam (lr={learning_rate})")
    print(f"Loss: categorical_crossentropy")
    print(f"Metrics: {[m if isinstance(m, str) else m.name for m in metrics]}")
    print("="*60 + "\n")
    
    return model


def create_model(input_shape, num_classes=2, learning_rate=0.001):
    """
    Create and compile the complete CNN-BiLSTM-Attention model.
    
    Args:
        input_shape (tuple): Shape of input data (time_steps, channels)
        num_classes (int): Number of output classes
        learning_rate (float): Learning rate for optimizer
        
    Returns:
        keras.Model: Compiled model ready for training
    """
    # Build model
    model = build_cnn_bilstm_attention_model(input_shape, num_classes)
    
    # Compile model
    model = compile_model(model, learning_rate)
    
    return model


if __name__ == "__main__":
    # Test model creation
    print("Testing model creation...\n")
    
    # Sample input shape (time_steps=256, channels=23)
    # This represents 256 time points with 23 EEG channels
    input_shape = (256, 23)
    
    # Create model
    model = create_model(input_shape, num_classes=2, learning_rate=0.001)
    
    # Test with random data
    import numpy as np
    batch_size = 8
    test_input = np.random.randn(batch_size, *input_shape)
    
    print("\nTesting forward pass...")
    predictions = model.predict(test_input, verbose=0)
    print(f"Input shape: {test_input.shape}")
    print(f"Output shape: {predictions.shape}")
    print(f"Sample predictions: {predictions[0]}")
    print(f"Sum of probabilities: {np.sum(predictions[0]):.4f}")
    
    print("\n" + "="*60)
    print("Model creation and testing completed successfully!")
    print("="*60)
