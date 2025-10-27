"""
Installation and Setup Verification Script
This script checks if all dependencies are properly installed and configured.
"""

import sys
import os

def print_header(text):
    """Print formatted header."""
    print("\n" + "="*60)
    print(text)
    print("="*60)

def check_python_version():
    """Check Python version."""
    print_header("CHECKING PYTHON VERSION")
    version = sys.version_info
    print(f"Python Version: {version.major}.{version.minor}.{version.micro}")
    
    if version.major >= 3 and version.minor >= 7:
        print("✅ Python version is compatible (>= 3.7)")
        return True
    else:
        print("❌ Python version is too old. Please upgrade to Python 3.7+")
        return False

def check_dependencies():
    """Check if all required packages are installed."""
    print_header("CHECKING DEPENDENCIES")
    
    dependencies = {
        'tensorflow': 'TensorFlow',
        'numpy': 'NumPy',
        'pandas': 'Pandas',
        'sklearn': 'Scikit-learn',
        'matplotlib': 'Matplotlib',
        'seaborn': 'Seaborn',
        'pyedflib': 'pyedflib'
    }
    
    all_installed = True
    
    for module, name in dependencies.items():
        try:
            if module == 'sklearn':
                import sklearn
                version = sklearn.__version__
            else:
                mod = __import__(module)
                version = mod.__version__
            print(f"✅ {name:15s} - Version {version}")
        except ImportError:
            print(f"❌ {name:15s} - NOT INSTALLED")
            all_installed = False
        except AttributeError:
            print(f"✅ {name:15s} - Installed (version unknown)")
    
    return all_installed

def check_tensorflow_gpu():
    """Check if TensorFlow can access GPU."""
    print_header("CHECKING GPU AVAILABILITY")
    
    try:
        import tensorflow as tf
        
        gpus = tf.config.list_physical_devices('GPU')
        
        if gpus:
            print(f"✅ GPU(s) found: {len(gpus)}")
            for i, gpu in enumerate(gpus):
                print(f"   GPU {i}: {gpu.name}")
            
            # Try to enable memory growth
            try:
                for gpu in gpus:
                    tf.config.experimental.set_memory_growth(gpu, True)
                print("✅ GPU memory growth enabled")
            except RuntimeError as e:
                print(f"⚠️  Could not enable memory growth: {e}")
        else:
            print("ℹ️  No GPU found. Will use CPU for training.")
            print("   (This is fine, but training will be slower)")
        
        return True
    except Exception as e:
        print(f"❌ Error checking GPU: {e}")
        return False

def check_project_structure():
    """Check if project structure is correct."""
    print_header("CHECKING PROJECT STRUCTURE")
    
    required_files = [
        'main.py',
        'train.py',
        'evaluate.py',
        'config.py',
        'requirements.txt',
        'utils/data_preprocessing.py',
        'utils/attention_layer.py',
        'models/cnn_bilstm_attention.py'
    ]
    
    required_dirs = [
        'utils',
        'models',
        'results'
    ]
    
    all_present = True
    
    print("\nChecking files:")
    for file in required_files:
        if os.path.exists(file):
            print(f"✅ {file}")
        else:
            print(f"❌ {file} - MISSING")
            all_present = False
    
    print("\nChecking directories:")
    for directory in required_dirs:
        if os.path.isdir(directory):
            print(f"✅ {directory}/")
        else:
            print(f"❌ {directory}/ - MISSING")
            all_present = False
    
    return all_present

def check_dataset():
    """Check if dataset is available."""
    print_header("CHECKING DATASET")
    
    dataset_path = "chb-mit-scalp-eeg-database-1.0.0"
    
    if os.path.exists(dataset_path):
        print(f"✅ Dataset directory found: {dataset_path}")
        
        # Check for some subject folders
        subjects = [f for f in os.listdir(dataset_path) if f.startswith('chb')]
        print(f"✅ Found {len(subjects)} subject folders")
        
        if len(subjects) > 0:
            print(f"   Example subjects: {', '.join(subjects[:5])}")
            return True
        else:
            print("⚠️  No subject folders found in dataset directory")
            return False
    else:
        print(f"⚠️  Dataset directory not found: {dataset_path}")
        print("   You'll need to download the CHB-MIT dataset")
        print("   or update the path in config.py")
        return False

def test_imports():
    """Test if key modules can be imported."""
    print_header("TESTING MODULE IMPORTS")
    
    try:
        print("Testing utils imports...")
        from utils.data_preprocessing import preprocess_data
        from utils.attention_layer import AttentionLayer
        print("✅ utils modules imported successfully")
        
        print("\nTesting models imports...")
        from models.cnn_bilstm_attention import create_model
        print("✅ models modules imported successfully")
        
        return True
    except ImportError as e:
        print(f"❌ Import error: {e}")
        return False
    except Exception as e:
        print(f"❌ Error: {e}")
        return False

def run_quick_model_test():
    """Run a quick test to create a model."""
    print_header("TESTING MODEL CREATION")
    
    try:
        import tensorflow as tf
        import numpy as np
        from models.cnn_bilstm_attention import create_model
        
        print("Creating model with input shape (256, 23)...")
        model = create_model(input_shape=(256, 23), num_classes=2)
        
        print("\nTesting forward pass with random data...")
        test_input = np.random.randn(4, 256, 23)
        predictions = model.predict(test_input, verbose=0)
        
        print(f"✅ Model created successfully")
        print(f"   Input shape: {test_input.shape}")
        print(f"   Output shape: {predictions.shape}")
        print(f"   Output sum (should be ~1): {predictions[0].sum():.4f}")
        
        return True
    except Exception as e:
        print(f"❌ Error creating model: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all verification tests."""
    print("""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                                                               ║
    ║        EPILEPTIC SEIZURE DETECTION - SETUP VERIFICATION       ║
    ║                                                               ║
    ╚═══════════════════════════════════════════════════════════════╝
    """)
    
    results = {
        'Python Version': check_python_version(),
        'Dependencies': check_dependencies(),
        'GPU Check': check_tensorflow_gpu(),
        'Project Structure': check_project_structure(),
        'Dataset': check_dataset(),
        'Module Imports': test_imports(),
        'Model Creation': run_quick_model_test()
    }
    
    # Summary
    print_header("VERIFICATION SUMMARY")
    
    for test, passed in results.items():
        status = "✅ PASSED" if passed else "❌ FAILED"
        print(f"{test:20s}: {status}")
    
    all_critical_passed = all([
        results['Python Version'],
        results['Dependencies'],
        results['Project Structure'],
        results['Module Imports']
    ])
    
    print("\n" + "="*60)
    if all_critical_passed:
        print("✅ ALL CRITICAL CHECKS PASSED!")
        print("\nYou're ready to run the pipeline:")
        print("   python main.py")
        
        if not results['Dataset']:
            print("\n⚠️  Note: Dataset not found.")
            print("   Download CHB-MIT dataset and update the path in config.py")
    else:
        print("❌ SOME CRITICAL CHECKS FAILED!")
        print("\nPlease fix the issues above before running the pipeline.")
        print("\nCommon fixes:")
        print("1. Make sure virtual environment is activated")
        print("2. Install dependencies: pip install -r requirements.txt")
        print("3. Check that all project files are present")
    
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
