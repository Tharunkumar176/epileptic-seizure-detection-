"""
Main Entry Point for Epileptic Seizure Detection Pipeline
This script orchestrates the complete workflow: data preprocessing, model training, and evaluation.
"""

import os
import sys
import argparse
import warnings
from datetime import datetime
import tensorflow as tf

warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from utils.data_preprocessing import preprocess_data
from models.cnn_bilstm_attention import create_model
from train import train_model
from evaluate import evaluate_model

# Configure TensorFlow
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'  # Reduce TensorFlow logging

# Enable GPU if available
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"✓ GPU(s) available: {len(gpus)}")
    except RuntimeError as e:
        print(f"GPU configuration error: {e}")
else:
    print("ℹ No GPU found. Running on CPU.")


def print_banner():
    """Print welcome banner."""
    banner = """
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║        EPILEPTIC SEIZURE DETECTION USING DEEP LEARNING        ║
    ║                                                               ║
    ║              CNN + BiLSTM + Attention Mechanism               ║
    ║                                                               ║
    ║                   CHB-MIT EEG Dataset                         ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """
    print(banner)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*67)


def run_pipeline(data_dir, epochs=50, batch_size=64, learning_rate=0.001,
                skip_training=False, skip_evaluation=False):
    """
    Run the complete seizure detection pipeline.
    
    Args:
        data_dir (str): Path to CHB-MIT dataset
        epochs (int): Number of training epochs
        batch_size (int): Batch size for training
        learning_rate (float): Learning rate for optimizer
        skip_training (bool): Skip training and use existing model
        skip_evaluation (bool): Skip evaluation step
        
    Returns:
        dict: Pipeline results including metrics
    """
    results = {}
    
    try:
        # ================================================================
        # STEP 1: DATA PREPROCESSING
        # ================================================================
        print("\n" + "="*67)
        print("STEP 1: DATA PREPROCESSING")
        print("="*67)
        
        print(f"\nLoading data from: {data_dir}")
        X_train, X_test, y_train, y_test = preprocess_data(data_dir)
        
        results['data_shape'] = {
            'X_train': X_train.shape,
            'X_test': X_test.shape,
            'y_train': y_train.shape,
            'y_test': y_test.shape
        }
        
        print("\n✓ Data preprocessing completed successfully!")
        
        # ================================================================
        # STEP 2: MODEL TRAINING
        # ================================================================
        if not skip_training:
            print("\n" + "="*67)
            print("STEP 2: MODEL TRAINING")
            print("="*67)
            
            model, history = train_model(
                X_train, y_train,
                X_test, y_test,
                epochs=epochs,
                batch_size=batch_size,
                validation_split=0.2,
                learning_rate=learning_rate
            )
            
            results['training_history'] = history.history
            results['model'] = model
            
            print("\n✓ Model training completed successfully!")
        else:
            print("\n⊗ Skipping training - using existing model")
        
        # ================================================================
        # STEP 3: MODEL EVALUATION
        # ================================================================
        if not skip_evaluation:
            print("\n" + "="*67)
            print("STEP 3: MODEL EVALUATION")
            print("="*67)
            
            metrics = evaluate_model(
                model_path='models/best_model.h5',
                X_test=X_test,
                y_test=y_test
            )
            
            results['evaluation_metrics'] = metrics
            
            print("\n✓ Model evaluation completed successfully!")
        else:
            print("\n⊗ Skipping evaluation")
        
        # ================================================================
        # PIPELINE SUMMARY
        # ================================================================
        print("\n" + "="*67)
        print("PIPELINE EXECUTION SUMMARY")
        print("="*67)
        
        print("\n✓ All pipeline steps completed successfully!")
        
        if 'evaluation_metrics' in results:
            metrics = results['evaluation_metrics']
            print("\n┌─────────────────────────────────────────────────────────────┐")
            print("│                    FINAL RESULTS                            │")
            print("├─────────────────────────────────────────────────────────────┤")
            print(f"│  Accuracy:  {metrics['accuracy']*100:6.2f}%                                      │")
            print(f"│  Precision: {metrics['precision']*100:6.2f}%                                      │")
            print(f"│  Recall:    {metrics['recall']*100:6.2f}%                                      │")
            print(f"│  F1-Score:  {metrics['f1_score']*100:6.2f}%                                      │")
            print(f"│  ROC AUC:   {metrics['roc_auc']*100:6.2f}%                                      │")
            print("└─────────────────────────────────────────────────────────────┘")
        
        print(f"\nResults saved in:")
        print(f"  • Models:        ./models/")
        print(f"  • Visualizations: ./results/")
        print(f"  • Logs:          ./logs/")
        
        return results
        
    except Exception as e:
        print(f"\n✗ Pipeline execution failed with error:")
        print(f"  {str(e)}")
        import traceback
        traceback.print_exc()
        return None


def main():
    """Main function to parse arguments and run pipeline."""
    parser = argparse.ArgumentParser(
        description='Epileptic Seizure Detection using CNN-BiLSTM-Attention',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Run complete pipeline
  python main.py --data_dir ./chb-mit-scalp-eeg-database-1.0.0
  
  # Run with custom hyperparameters
  python main.py --data_dir ./chb-mit-scalp-eeg-database-1.0.0 --epochs 100 --batch_size 32
  
  # Skip training and only evaluate
  python main.py --data_dir ./chb-mit-scalp-eeg-database-1.0.0 --skip_training
  
  # Train only, skip evaluation
  python main.py --data_dir ./chb-mit-scalp-eeg-database-1.0.0 --skip_evaluation
        """
    )
    
    parser.add_argument(
        '--data_dir',
        type=str,
        default='/Users/tharun/Desktop/chb_mit_eplipesy/chb-mit-scalp-eeg-database-1.0.0',
        help='Path to CHB-MIT dataset directory'
    )
    
    parser.add_argument(
        '--epochs',
        type=int,
        default=50,
        help='Number of training epochs (default: 50)'
    )
    
    parser.add_argument(
        '--batch_size',
        type=int,
        default=64,
        help='Batch size for training (default: 64)'
    )
    
    parser.add_argument(
        '--learning_rate',
        type=float,
        default=0.001,
        help='Learning rate for optimizer (default: 0.001)'
    )
    
    parser.add_argument(
        '--skip_training',
        action='store_true',
        help='Skip training and use existing model'
    )
    
    parser.add_argument(
        '--skip_evaluation',
        action='store_true',
        help='Skip evaluation step'
    )
    
    args = parser.parse_args()
    
    # Print banner
    print_banner()
    
    # Display configuration
    print("\nConfiguration:")
    print(f"  • Data Directory:  {args.data_dir}")
    print(f"  • Epochs:          {args.epochs}")
    print(f"  • Batch Size:      {args.batch_size}")
    print(f"  • Learning Rate:   {args.learning_rate}")
    print(f"  • Skip Training:   {args.skip_training}")
    print(f"  • Skip Evaluation: {args.skip_evaluation}")
    
    # Verify data directory exists
    if not os.path.exists(args.data_dir):
        print(f"\n✗ Error: Data directory not found: {args.data_dir}")
        print("Please provide a valid path to the CHB-MIT dataset.")
        return
    
    # Run pipeline
    results = run_pipeline(
        data_dir=args.data_dir,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        skip_training=args.skip_training,
        skip_evaluation=args.skip_evaluation
    )
    
    # Print final status
    print("\n" + "="*67)
    if results is not None:
        print("✓ PIPELINE COMPLETED SUCCESSFULLY!")
    else:
        print("✗ PIPELINE FAILED!")
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*67 + "\n")


if __name__ == "__main__":
    main()
