"""
Models package for epileptic seizure detection.
Contains the CNN-BiLSTM-Attention model architecture.
"""

from .cnn_bilstm_attention import create_model, build_cnn_bilstm_attention_model, compile_model

__all__ = [
    'create_model',
    'build_cnn_bilstm_attention_model',
    'compile_model'
]
