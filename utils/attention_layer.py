"""
Custom Attention Layer for the CNN-BiLSTM model
This layer computes attention weights and creates context vectors from BiLSTM outputs.
"""

import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np


class AttentionLayer(layers.Layer):
    """
    Custom Attention Layer that computes attention weights and context vectors.
    
    This layer applies an attention mechanism to focus on the most important time steps
    in the sequence output from the BiLSTM layer.
    
    The attention mechanism:
    1. Computes attention scores for each time step
    2. Applies softmax to get attention weights
    3. Computes weighted sum of inputs to create context vector
    """
    
    def __init__(self, return_sequences=False, **kwargs):
        """
        Initialize the Attention Layer.
        
        Args:
            return_sequences (bool): Whether to return the full sequence or just context vector
            **kwargs: Additional keyword arguments for the parent Layer class
        """
        super(AttentionLayer, self).__init__(**kwargs)
        self.return_sequences = return_sequences
        
    def build(self, input_shape):
        """
        Build the layer - create weight variables.
        
        Args:
            input_shape: Shape of the input tensor (batch_size, time_steps, features)
        """
        # Get the feature dimension (last dimension)
        self.feature_dim = input_shape[-1]
        
        # Weight matrix for computing attention scores
        self.W = self.add_weight(
            name='attention_weight',
            shape=(self.feature_dim, self.feature_dim),
            initializer='glorot_uniform',
            trainable=True
        )
        
        # Bias for attention scores
        self.b = self.add_weight(
            name='attention_bias',
            shape=(self.feature_dim,),
            initializer='zeros',
            trainable=True
        )
        
        # Context vector for computing attention scores
        self.u = self.add_weight(
            name='attention_context',
            shape=(self.feature_dim, 1),
            initializer='glorot_uniform',
            trainable=True
        )
        
        super(AttentionLayer, self).build(input_shape)
        
    def call(self, inputs, mask=None):
        """
        Forward pass of the attention layer.
        
        Args:
            inputs: Input tensor from BiLSTM (batch_size, time_steps, features)
            mask: Optional mask for the inputs
            
        Returns:
            Context vector (batch_size, features) or 
            Weighted inputs (batch_size, time_steps, features) if return_sequences=True
        """
        # Compute attention scores
        # inputs shape: (batch_size, time_steps, features)
        # W shape: (features, features)
        # Result: (batch_size, time_steps, features)
        score = tf.nn.tanh(tf.tensordot(inputs, self.W, axes=1) + self.b)
        
        # Compute attention weights using softmax
        # u shape: (features, 1)
        # attention_weights shape: (batch_size, time_steps, 1)
        attention_weights = tf.nn.softmax(
            tf.tensordot(score, self.u, axes=1), 
            axis=1
        )
        
        # Apply mask if provided
        if mask is not None:
            # Expand mask to match attention weights shape
            mask = tf.cast(mask, dtype=tf.float32)
            mask = tf.expand_dims(mask, axis=-1)
            attention_weights = attention_weights * mask
            
            # Renormalize attention weights
            attention_weights = attention_weights / (
                tf.reduce_sum(attention_weights, axis=1, keepdims=True) + 1e-10
            )
        
        # Compute context vector as weighted sum
        # inputs shape: (batch_size, time_steps, features)
        # attention_weights shape: (batch_size, time_steps, 1)
        # context_vector shape: (batch_size, features)
        if self.return_sequences:
            # Return weighted inputs for each time step
            weighted_inputs = inputs * attention_weights
            return weighted_inputs
        else:
            # Return single context vector
            context_vector = tf.reduce_sum(inputs * attention_weights, axis=1)
            return context_vector
    
    def compute_output_shape(self, input_shape):
        """
        Compute the output shape of the layer.
        
        Args:
            input_shape: Shape of the input tensor
            
        Returns:
            Output shape tuple
        """
        if self.return_sequences:
            return input_shape
        else:
            return (input_shape[0], input_shape[-1])
    
    def get_config(self):
        """
        Get the configuration of the layer for serialization.
        
        Returns:
            dict: Configuration dictionary
        """
        config = super(AttentionLayer, self).get_config()
        config.update({
            'return_sequences': self.return_sequences
        })
        return config
    
    @classmethod
    def from_config(cls, config):
        """
        Create layer from configuration.
        
        Args:
            config (dict): Configuration dictionary
            
        Returns:
            AttentionLayer: New instance of the layer
        """
        return cls(**config)


# Alternative simpler attention implementation
class SimpleAttention(layers.Layer):
    """
    Simplified Attention Layer with fewer parameters.
    """
    
    def __init__(self, **kwargs):
        super(SimpleAttention, self).__init__(**kwargs)
        
    def build(self, input_shape):
        """Build the layer."""
        self.W = self.add_weight(
            name='attention_weight',
            shape=(input_shape[-1], 1),
            initializer='glorot_uniform',
            trainable=True
        )
        super(SimpleAttention, self).build(input_shape)
        
    def call(self, inputs):
        """Forward pass."""
        # Compute attention scores
        attention_scores = tf.nn.tanh(tf.matmul(inputs, self.W))
        
        # Apply softmax to get attention weights
        attention_weights = tf.nn.softmax(attention_scores, axis=1)
        
        # Compute context vector
        context_vector = tf.reduce_sum(inputs * attention_weights, axis=1)
        
        return context_vector
    
    def compute_output_shape(self, input_shape):
        """Compute output shape."""
        return (input_shape[0], input_shape[-1])


if __name__ == "__main__":
    # Test the attention layer
    print("Testing Attention Layer...")
    
    # Create sample input (batch_size=2, time_steps=10, features=64)
    sample_input = tf.random.normal((2, 10, 64))
    
    # Test AttentionLayer
    attention_layer = AttentionLayer()
    output = attention_layer(sample_input)
    
    print(f"Input shape: {sample_input.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Expected output shape: (2, 64)")
    
    # Test SimpleAttention
    simple_attention = SimpleAttention()
    simple_output = simple_attention(sample_input)
    
    print(f"\nSimple Attention Output shape: {simple_output.shape}")
    
    print("\nAttention Layer test completed successfully!")
