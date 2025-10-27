"""
Evaluation Script for CNN-BiLSTM-Attention Model
This module evaluates the trained model and generates performance metrics.
"""

import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import tensorflow as tf
from tensorflow.keras.models import load_model
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_curve,
    auc
)

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.attention_layer import AttentionLayer
from utils.data_preprocessing import preprocess_data

# Set style for plots
sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (12, 8)


def plot_confusion_matrix(y_true, y_pred, save_path='results/confusion_matrix.png'):
    """
    Plot and save confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        save_path (str): Path to save the plot
    """
    print("\n" + "="*60)
    print("GENERATING CONFUSION MATRIX")
    print("="*60)
    
    # Compute confusion matrix
    cm = confusion_matrix(y_true, y_pred)
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Plot heatmap
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=['Non-Seizure', 'Seizure'],
        yticklabels=['Non-Seizure', 'Seizure'],
        cbar_kws={'label': 'Count'}
    )
    
    plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
    plt.ylabel('True Label', fontsize=12, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12, fontweight='bold')
    
    # Add percentage annotations
    total = np.sum(cm)
    for i in range(2):
        for j in range(2):
            percentage = (cm[i, j] / total) * 100
            plt.text(j + 0.5, i + 0.7, f'({percentage:.1f}%)', 
                    ha='center', va='center', fontsize=10, color='gray')
    
    plt.tight_layout()
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    # Save figure
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"Confusion matrix saved to: {save_path}")
    
    plt.show()
    plt.close()
    
    return cm


def plot_roc_curve(y_true, y_pred_proba, save_path='results/roc_curve.png'):
    """
    Plot and save ROC curve.
    
    Args:
        y_true: True labels
        y_pred_proba: Predicted probabilities for positive class
        save_path (str): Path to save the plot
    """
    print("\n" + "="*60)
    print("GENERATING ROC CURVE")
    print("="*60)
    
    # Compute ROC curve
    fpr, tpr, thresholds = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    # Create figure
    plt.figure(figsize=(10, 8))
    
    # Plot ROC curve
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--', 
             label='Random Classifier')
    
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    plt.title('Receiver Operating Characteristic (ROC) Curve', 
              fontsize=16, fontweight='bold', pad=20)
    plt.legend(loc='lower right', fontsize=12)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"ROC curve saved to: {save_path}")
    
    plt.show()
    plt.close()
    
    return roc_auc


def save_metrics_report(metrics_dict, save_path='results/metrics_report.txt'):
    """
    Save evaluation metrics to a text file.
    
    Args:
        metrics_dict (dict): Dictionary containing all metrics
        save_path (str): Path to save the report
    """
    print("\n" + "="*60)
    print("SAVING METRICS REPORT")
    print("="*60)
    
    # Create directory if it doesn't exist
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    
    with open(save_path, 'w') as f:
        f.write("="*60 + "\n")
        f.write("EPILEPTIC SEIZURE DETECTION - MODEL EVALUATION REPORT\n")
        f.write("="*60 + "\n")
        f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("="*60 + "\n\n")
        
        f.write("OVERALL METRICS:\n")
        f.write("-" * 60 + "\n")
        f.write(f"Accuracy:  {metrics_dict['accuracy']:.4f} ({metrics_dict['accuracy']*100:.2f}%)\n")
        f.write(f"Precision: {metrics_dict['precision']:.4f} ({metrics_dict['precision']*100:.2f}%)\n")
        f.write(f"Recall:    {metrics_dict['recall']:.4f} ({metrics_dict['recall']*100:.2f}%)\n")
        f.write(f"F1-Score:  {metrics_dict['f1_score']:.4f} ({metrics_dict['f1_score']*100:.2f}%)\n")
        f.write(f"ROC AUC:   {metrics_dict['roc_auc']:.4f} ({metrics_dict['roc_auc']*100:.2f}%)\n")
        f.write("-" * 60 + "\n\n")
        
        f.write("DETAILED CLASSIFICATION REPORT:\n")
        f.write("-" * 60 + "\n")
        f.write(metrics_dict['classification_report'])
        f.write("\n" + "-" * 60 + "\n\n")
        
        f.write("CONFUSION MATRIX:\n")
        f.write("-" * 60 + "\n")
        cm = metrics_dict['confusion_matrix']
        f.write(f"                Predicted Non-Seizure  Predicted Seizure\n")
        f.write(f"Actual Non-Seizure:     {cm[0][0]:8d}          {cm[0][1]:8d}\n")
        f.write(f"Actual Seizure:         {cm[1][0]:8d}          {cm[1][1]:8d}\n")
        f.write("-" * 60 + "\n\n")
        
        f.write("="*60 + "\n")
    
    print(f"Metrics report saved to: {save_path}")


def evaluate_model(model_path='models/best_model.h5', X_test=None, y_test=None):
    """
    Evaluate the trained model on test data.
    
    Args:
        model_path (str): Path to the saved model
        X_test: Test data (if None, will load from preprocessing)
        y_test: Test labels (if None, will load from preprocessing)
        
    Returns:
        dict: Dictionary containing all evaluation metrics
    """
    print("\n" + "="*60)
    print("EPILEPTIC SEIZURE DETECTION - MODEL EVALUATION")
    print("="*60)
    print(f"Start time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    # Load model
    print("\n[1/5] Loading trained model...")
    print(f"Model path: {model_path}")
    
    if not os.path.exists(model_path):
        print(f"Error: Model file not found at {model_path}")
        return None
    
    # Load model with custom objects
    model = load_model(
        model_path,
        custom_objects={'AttentionLayer': AttentionLayer}
    )
    print("✓ Model loaded successfully")
    
    # Load test data if not provided
    if X_test is None or y_test is None:
        print("\n[2/5] Loading and preprocessing test data...")
        DATA_DIR = "/Users/tharun/Desktop/chb_mit_eplipesy/chb-mit-scalp-eeg-database-1.0.0"
        _, X_test, _, y_test = preprocess_data(DATA_DIR)
        print("✓ Test data loaded successfully")
    else:
        print("\n[2/5] Using provided test data...")
        print(f"✓ Test samples: {X_test.shape[0]}")
    
    # Make predictions
    print("\n[3/5] Making predictions on test data...")
    y_pred_proba = model.predict(X_test, verbose=1)
    y_pred = np.argmax(y_pred_proba, axis=1)
    y_true = np.argmax(y_test, axis=1)
    
    print(f"✓ Predictions completed")
    print(f"  Test samples: {len(y_test)}")
    print(f"  Predicted Seizures: {np.sum(y_pred)} ({100*np.sum(y_pred)/len(y_pred):.2f}%)")
    print(f"  Actual Seizures: {np.sum(y_true)} ({100*np.sum(y_true)/len(y_true):.2f}%)")
    
    # Calculate metrics
    print("\n[4/5] Calculating evaluation metrics...")
    
    accuracy = accuracy_score(y_true, y_pred)
    precision = precision_score(y_true, y_pred, average='binary')
    recall = recall_score(y_true, y_pred, average='binary')
    f1 = f1_score(y_true, y_pred, average='binary')
    
    print("\n" + "="*60)
    print("EVALUATION METRICS")
    print("="*60)
    print(f"Accuracy:  {accuracy:.4f} ({accuracy*100:.2f}%)")
    print(f"Precision: {precision:.4f} ({precision*100:.2f}%)")
    print(f"Recall:    {recall:.4f} ({recall*100:.2f}%)")
    print(f"F1-Score:  {f1:.4f} ({f1*100:.2f}%)")
    print("="*60)
    
    # Classification report
    print("\n" + "="*60)
    print("CLASSIFICATION REPORT")
    print("="*60)
    class_names = ['Non-Seizure', 'Seizure']
    report = classification_report(y_true, y_pred, target_names=class_names)
    print(report)
    print("="*60)
    
    # Plot confusion matrix
    print("\n[5/5] Generating visualizations...")
    cm = plot_confusion_matrix(y_true, y_pred, save_path='results/confusion_matrix.png')
    
    # Plot ROC curve
    roc_auc = plot_roc_curve(y_true, y_pred_proba[:, 1], save_path='results/roc_curve.png')
    
    # Prepare metrics dictionary
    metrics_dict = {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'confusion_matrix': cm,
        'classification_report': report
    }
    
    # Save metrics report
    save_metrics_report(metrics_dict, save_path='results/metrics_report.txt')
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETED SUCCESSFULLY!")
    print(f"End time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*60)
    
    return metrics_dict


if __name__ == "__main__":
    # Evaluate the model
    metrics = evaluate_model(
        model_path='models/best_model.h5'
    )
    
    if metrics:
        print("\n" + "="*60)
        print("SUMMARY")
        print("="*60)
        print(f"✓ Model Accuracy: {metrics['accuracy']*100:.2f}%")
        print(f"✓ Precision: {metrics['precision']*100:.2f}%")
        print(f"✓ Recall: {metrics['recall']*100:.2f}%")
        print(f"✓ F1-Score: {metrics['f1_score']*100:.2f}%")
        print(f"✓ ROC AUC: {metrics['roc_auc']*100:.2f}%")
        print("="*60)
