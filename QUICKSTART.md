# Quick Start Guide - Epileptic Seizure Detection

This guide will help you get started with the project quickly.

## Step 1: Setup Virtual Environment

The virtual environment is already created. Just activate it:

```bash
source .venv/bin/activate  # On macOS/Linux
# or
.venv\Scripts\activate     # On Windows
```

## Step 2: Verify Installation

Check if all packages are installed:

```bash
pip list | grep -E "tensorflow|numpy|pandas|scikit-learn|matplotlib|seaborn|pyedflib"
```

## Step 3: Verify Dataset

Make sure your CHB-MIT dataset is in the correct location:

```bash
ls chb-mit-scalp-eeg-database-1.0.0/
```

You should see folders like `chb01/`, `chb02/`, etc.

## Step 4: Test Individual Components (Optional)

### Test Attention Layer
```bash
python utils/attention_layer.py
```

### Test Model Creation
```bash
python models/cnn_bilstm_attention.py
```

### Test Data Preprocessing
```bash
python utils/data_preprocessing.py
```

## Step 5: Run the Complete Pipeline

### Option A: Run everything with default settings
```bash
python main.py
```

### Option B: Run with custom parameters
```bash
python main.py --epochs 30 --batch_size 32 --learning_rate 0.0005
```

### Option C: Run individual steps

**Train only:**
```bash
python train.py
```

**Evaluate only (after training):**
```bash
python evaluate.py
```

**Evaluate existing model:**
```bash
python main.py --skip_training
```

## Step 6: Monitor Training

### View real-time training progress
Training progress will be displayed in the terminal with:
- Current epoch
- Training/validation loss
- Training/validation accuracy
- Precision and recall metrics

### Use TensorBoard (Optional)
```bash
tensorboard --logdir=logs/fit
```
Then open your browser to `http://localhost:6006`

## Step 7: Check Results

After training, check the `results/` folder for:

1. **Training History Plot** (`training_history.png`)
   - Accuracy curves
   - Loss curves
   - Precision/Recall curves

2. **Confusion Matrix** (`confusion_matrix.png`)
   - Visual representation of predictions

3. **ROC Curve** (`roc_curve.png`)
   - Model discrimination capability

4. **Metrics Report** (`metrics_report.txt`)
   - Detailed text report with all metrics

## Expected Output

After successful completion, you should see:

```
┌─────────────────────────────────────────────────────────────┐
│                    FINAL RESULTS                            │
├─────────────────────────────────────────────────────────────┤
│  Accuracy:  95.00%                                          │
│  Precision: 94.50%                                          │
│  Recall:    93.80%                                          │
│  F1-Score:  94.15%                                          │
│  ROC AUC:   97.20%                                          │
└─────────────────────────────────────────────────────────────┘
```

## Common Commands

### Check Python version
```bash
python --version
```

### Check TensorFlow installation
```bash
python -c "import tensorflow as tf; print(tf.__version__)"
```

### Check GPU availability
```bash
python -c "import tensorflow as tf; print('GPUs:', tf.config.list_physical_devices('GPU'))"
```

### Update dependencies
```bash
pip install -r requirements.txt --upgrade
```

## Troubleshooting

### Issue: Import errors for TensorFlow/Keras
**Solution:** Make sure you're in the virtual environment and TensorFlow is installed:
```bash
pip install tensorflow --upgrade
```

### Issue: Out of memory error
**Solution:** Reduce batch size:
```bash
python main.py --batch_size 32
```

### Issue: Data not found
**Solution:** Update the data path in `main.py` or use the `--data_dir` flag:
```bash
python main.py --data_dir /path/to/your/chb-mit-scalp-eeg-database-1.0.0
```

### Issue: Training too slow
**Solutions:**
- Reduce the number of subjects in `config.py`
- Reduce `MAX_FILES_PER_SUBJECT` in `config.py`
- Reduce number of epochs: `python main.py --epochs 20`

## Customization

### Change which subjects to load
Edit `config.py`:
```python
SUBJECTS = ['chb01', 'chb02', 'chb03', 'chb04', 'chb05']
```

### Adjust model architecture
Edit `models/cnn_bilstm_attention.py` to modify:
- Number of CNN layers
- Filter sizes
- LSTM units
- Dense layer sizes

### Change hyperparameters
Edit `config.py` or use command-line arguments:
```bash
python main.py --epochs 100 --batch_size 32 --learning_rate 0.0001
```

## Next Steps

1. **Experiment with hyperparameters** to improve accuracy
2. **Add more subjects** to increase dataset size
3. **Implement data augmentation** for better generalization
4. **Try different architectures** (e.g., Transformer-based models)
5. **Analyze attention weights** to understand what the model learns

## Help

For more details, see:
- `README.md` - Complete documentation
- `config.py` - All configuration parameters
- Individual Python files - Detailed code comments

## Performance Tips

1. **Use GPU** for faster training (automatically detected)
2. **Start small** - Test with 2-3 subjects first
3. **Monitor memory** - Reduce batch size if needed
4. **Save checkpoints** - Best model is automatically saved
5. **Use TensorBoard** - Monitor training in real-time

---

**Happy Training! 🚀**
