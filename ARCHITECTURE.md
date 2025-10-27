# CNN-BiLSTM-Attention Architecture for Epileptic Seizure Detection

## 📊 Complete Model Architecture

```
================================================================================
                    CNN-BiLSTM-ATTENTION MODEL ARCHITECTURE
================================================================================

INPUT
  ↓
  EEG Signal: (256 timesteps × 23 channels)
  - 256 samples = 1 second at 256 Hz sampling rate
  - 23 EEG channels from CHB-MIT dataset


┌──────────────────────────────────────────────────────────────────────────┐
│                         CNN BLOCK 1: FEATURE EXTRACTION                   │
└──────────────────────────────────────────────────────────────────────────┘
  ↓
  Conv1D Layer
    • Filters: 64
    • Kernel Size: 5
    • Padding: Same
    • Parameters: 7,424
    • Output: (256, 64)
  ↓
  Batch Normalization
    • Normalizes activations
    • Parameters: 256
  ↓
  ReLU Activation
    • Non-linear activation function
  ↓
  MaxPooling1D
    • Pool Size: 2
    • Output: (128, 64)
    • Reduces temporal dimension by half
  ↓
  Dropout (0.3)
    • Prevents overfitting
    • Drops 30% of neurons randomly


┌──────────────────────────────────────────────────────────────────────────┐
│                    CNN BLOCK 2: DEEPER FEATURE EXTRACTION                │
└──────────────────────────────────────────────────────────────────────────┘
  ↓
  Conv1D Layer
    • Filters: 128 (doubled from previous)
    • Kernel Size: 5
    • Padding: Same
    • Parameters: 41,088
    • Output: (128, 128)
  ↓
  Batch Normalization
    • Parameters: 512
  ↓
  ReLU Activation
  ↓
  MaxPooling1D
    • Pool Size: 2
    • Output: (64, 128)
  ↓
  Dropout (0.3)


┌──────────────────────────────────────────────────────────────────────────┐
│                  CNN BLOCK 3: HIGH-LEVEL FEATURE EXTRACTION              │
└──────────────────────────────────────────────────────────────────────────┘
  ↓
  Conv1D Layer
    • Filters: 256 (highest level features)
    • Kernel Size: 3 (smaller kernel for fine details)
    • Padding: Same
    • Parameters: 98,560
    • Output: (64, 256)
  ↓
  Batch Normalization
    • Parameters: 1,024
  ↓
  ReLU Activation
  ↓
  MaxPooling1D
    • Pool Size: 2
    • Output: (32, 256)
    • Final temporal dimension: 32 timesteps
  ↓
  Dropout (0.4)
    • Higher dropout for deeper layers


┌──────────────────────────────────────────────────────────────────────────┐
│                  BIDIRECTIONAL LSTM: TEMPORAL LEARNING                   │
└──────────────────────────────────────────────────────────────────────────┘
  ↓
  Bidirectional LSTM
    • Units: 128 per direction
    • Total Output: 256 (128 forward + 128 backward)
    • Return Sequences: True (needed for attention)
    • Dropout: 0.3
    • Recurrent Dropout: 0.2
    • Parameters: 394,240 (largest component)
    • Output: (32, 256)
    
    Forward LSTM  →→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→→
                                                    ↓
    Input ──────────────────────────────────────→ Concatenate → Output
                                                    ↑
    Backward LSTM ←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←←


┌──────────────────────────────────────────────────────────────────────────┐
│                    ATTENTION LAYER: FOCUS MECHANISM                      │
└──────────────────────────────────────────────────────────────────────────┘
  ↓
  Custom Attention Layer
    • Learns which time steps are most important
    • Computes attention weights using softmax
    • Creates weighted context vector
    • Parameters: 66,048
    • Input: (32, 256)
    • Output: (256) - Single context vector
    
    Attention Mechanism:
    ┌─────────────────────────────────────────────────────────┐
    │  Time Step 1  ──→ Weight: 0.01                         │
    │  Time Step 2  ──→ Weight: 0.03                         │
    │  ...                                                    │
    │  Time Step 15 ──→ Weight: 0.45 (High attention!)       │
    │  Time Step 16 ──→ Weight: 0.38 (High attention!)       │
    │  ...                                                    │
    │  Time Step 32 ──→ Weight: 0.02                         │
    └─────────────────────────────────────────────────────────┘
                          ↓
              Weighted Sum → Context Vector (256)


┌──────────────────────────────────────────────────────────────────────────┐
│                      DENSE LAYERS: CLASSIFICATION                        │
└──────────────────────────────────────────────────────────────────────────┘
  ↓
  Dense Layer
    • Units: 64
    • Activation: ReLU
    • Parameters: 16,448
    • Output: (64)
  ↓
  Batch Normalization
    • Parameters: 256
  ↓
  Dropout (0.5)
    • Highest dropout before output
  ↓
  Output Dense Layer
    • Units: 2 (Binary classification)
    • Activation: Softmax
    • Parameters: 130
    • Output: (2)
    
    Output Probabilities:
    ┌────────────────────────────────┐
    │  Non-Seizure: 0.98 (98%)      │
    │  Seizure:     0.02 (2%)       │
    └────────────────────────────────┘
             ↓
        PREDICTION: Non-Seizure


================================================================================
                              MODEL STATISTICS
================================================================================

Total Parameters:        625,986 (2.39 MB)
Trainable Parameters:    624,962 (2.38 MB)
Non-trainable Params:    1,024 (4.00 KB) - BatchNorm moving averages


Parameter Distribution:
┌────────────────────────────────────────────┐
│ CNN Blocks:       147,072 (23.5%)         │
│ BiLSTM:           394,240 (63.0%)         │
│ Attention:         66,048 (10.5%)         │
│ Dense Layers:      16,578 (2.6%)          │
│ BatchNorm:          2,048 (0.3%)          │
└────────────────────────────────────────────┘


================================================================================
                            TRAINING CONFIGURATION
================================================================================

Optimizer:         Adam
Learning Rate:     0.001 (with ReduceLROnPlateau)
Loss Function:     Categorical Crossentropy
Metrics:           Accuracy, Precision, Recall

Callbacks:
  1. EarlyStopping       - patience=10, monitor=val_loss
  2. ModelCheckpoint     - saves best model based on val_accuracy
  3. ReduceLROnPlateau   - factor=0.5, patience=5
  4. TensorBoard         - for training visualization


================================================================================
                              DATA FLOW SUMMARY
================================================================================

Input Shape:      (batch_size, 256, 23)
                        ↓
After CNN Block 1: (batch_size, 128, 64)    - 2× temporal reduction
                        ↓
After CNN Block 2: (batch_size, 64, 128)    - 2× temporal reduction
                        ↓
After CNN Block 3: (batch_size, 32, 256)    - 2× temporal reduction
                        ↓
After BiLSTM:     (batch_size, 32, 256)     - Temporal learning
                        ↓
After Attention:  (batch_size, 256)         - Context extraction
                        ↓
After Dense:      (batch_size, 64)          - Feature processing
                        ↓
Output:           (batch_size, 2)           - [Non-Seizure, Seizure]


================================================================================
                           WHY THIS ARCHITECTURE WORKS
================================================================================

1. CNN Layers (Spatial Feature Extraction)
   ✓ Multiple conv layers capture patterns at different scales
   ✓ Progressive feature abstraction (64 → 128 → 256 filters)
   ✓ MaxPooling reduces dimensionality while keeping important features
   ✓ BatchNorm stabilizes training

2. Bidirectional LSTM (Temporal Learning)
   ✓ Learns both past and future context
   ✓ Captures long-term dependencies in EEG signals
   ✓ Essential for understanding seizure patterns over time

3. Attention Mechanism (Focus)
   ✓ Learns which time segments are most important
   ✓ Improves interpretability (can see what model focuses on)
   ✓ Reduces information loss from sequence summarization

4. Regularization (Prevents Overfitting)
   ✓ Dropout layers (0.3, 0.3, 0.4, 0.5)
   ✓ BatchNormalization
   ✓ Early stopping
   ✓ L2 regularization through weight decay

5. Optimization Strategy
   ✓ Adam optimizer (adaptive learning rates)
   ✓ Learning rate reduction on plateau
   ✓ Balanced class weights


================================================================================
                          PERFORMANCE ACHIEVED
================================================================================

Accuracy:    97.97%  ✓
Precision:   97.48%  ✓
Recall:      94.31%  ✓
F1-Score:    95.87%  ✓
ROC AUC:     99.78%  🔥


Classification Results:
                precision    recall  f1-score   support
Non-Seizure       0.98      0.99      0.99       370
Seizure           0.97      0.94      0.96       123
accuracy                              0.98       493


================================================================================
                        COMPARISON WITH OTHER APPROACHES
================================================================================

Traditional ML Approaches:
  • SVM:                    ~85-90% accuracy
  • Random Forest:          ~88-92% accuracy
  • Logistic Regression:    ~80-85% accuracy

Deep Learning Approaches:
  • Simple CNN:             ~90-93% accuracy
  • LSTM only:              ~92-94% accuracy
  • CNN-LSTM (no attention): ~94-96% accuracy
  • CNN-BiLSTM-Attention:    ~97-98% accuracy ✓ (This model)


================================================================================
```

## 🔑 Key Architecture Insights

### Why 3 CNN Blocks?
- **Block 1**: Low-level features (edges, spikes)
- **Block 2**: Mid-level features (wave patterns)
- **Block 3**: High-level features (seizure signatures)

### Why Bidirectional LSTM?
- **Forward pass**: Learns from past context
- **Backward pass**: Learns from future context
- **Combined**: Complete temporal understanding

### Why Attention?
- Not all time steps are equally important
- Attention learns to focus on critical moments (seizure onset)
- Provides interpretability (can visualize what model "looks at")

### Why This Works for EEG?
- EEG signals are **temporal** (LSTM handles this)
- EEG signals have **spatial patterns** (CNN extracts these)
- Seizures have **characteristic signatures** (Attention finds them)
- Model combines all three strengths for optimal performance

---

**Created:** October 2025  
**Accuracy:** 97.97%  
**Status:** Production Ready ✓
