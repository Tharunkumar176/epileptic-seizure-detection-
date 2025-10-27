"""
Data preprocessing module for CHB-MIT Epileptic Seizure Detection
This module handles loading, preprocessing, and preparing EEG data for model training.
"""

import os
import numpy as np
import pandas as pd
import pyedflib
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.utils import to_categorical
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)


def load_edf_file(file_path):
    """
    Load EEG data from an EDF file.
    
    Args:
        file_path (str): Path to the EDF file
        
    Returns:
        numpy.ndarray: EEG signals data
        list: Channel names
        float: Sampling frequency
    """
    try:
        with pyedflib.EdfReader(file_path) as f:
            n_channels = f.signals_in_file
            signal_labels = f.getSignalLabels()
            sample_freq = f.getSampleFrequency(0)
            
            # Read all channels
            signals = np.zeros((n_channels, f.getNSamples()[0]))
            for i in range(n_channels):
                signals[i, :] = f.readSignal(i)
                
        return signals, signal_labels, sample_freq
    except Exception as e:
        print(f"Error loading {file_path}: {str(e)}")
        return None, None, None


def parse_seizure_annotations(summary_file):
    """
    Parse seizure annotations from summary file.
    
    Args:
        summary_file (str): Path to summary file
        
    Returns:
        dict: Dictionary mapping file names to seizure intervals
    """
    seizure_dict = {}
    
    if not os.path.exists(summary_file):
        return seizure_dict
    
    with open(summary_file, 'r') as f:
        lines = f.readlines()
    
    current_file = None
    for line in lines:
        line = line.strip()
        if 'File Name:' in line:
            current_file = line.split(':')[1].strip()
            seizure_dict[current_file] = []
        elif 'Seizure Start Time:' in line and current_file:
            start_time = int(line.split(':')[1].strip().split()[0])
            seizure_dict[current_file].append({'start': start_time})
        elif 'Seizure End Time:' in line and current_file:
            end_time = int(line.split(':')[1].strip().split()[0])
            if seizure_dict[current_file]:
                seizure_dict[current_file][-1]['end'] = end_time
    
    return seizure_dict


def create_segments(signals, labels, segment_length=256, overlap=128):
    """
    Create overlapping segments from continuous EEG signals.
    
    Args:
        signals (numpy.ndarray): EEG signals (channels, samples)
        labels (numpy.ndarray): Binary labels for each sample
        segment_length (int): Length of each segment in samples
        overlap (int): Overlap between consecutive segments
        
    Returns:
        numpy.ndarray: Segmented data (segments, segment_length, channels)
        numpy.ndarray: Labels for each segment
    """
    n_channels, n_samples = signals.shape
    step = segment_length - overlap
    
    segments = []
    segment_labels = []
    
    for start in range(0, n_samples - segment_length + 1, step):
        end = start + segment_length
        segment = signals[:, start:end].T  # Transpose to (time_steps, channels)
        segments.append(segment)
        
        # Label is 1 if any sample in segment is seizure
        segment_label = 1 if np.any(labels[start:end] == 1) else 0
        segment_labels.append(segment_label)
    
    return np.array(segments), np.array(segment_labels)


def load_chb_mit_data(data_dir, subjects=['chb01'], max_files_per_subject=5):
    """
    Load and preprocess CHB-MIT dataset.
    
    Args:
        data_dir (str): Root directory of the CHB-MIT dataset
        subjects (list): List of subject IDs to load
        max_files_per_subject (int): Maximum number of files to load per subject
        
    Returns:
        numpy.ndarray: Segmented EEG data
        numpy.ndarray: Corresponding labels
    """
    all_segments = []
    all_labels = []
    
    for subject in subjects:
        print(f"\nProcessing subject: {subject}")
        subject_dir = os.path.join(data_dir, subject)
        
        if not os.path.exists(subject_dir):
            print(f"Subject directory not found: {subject_dir}")
            continue
        
        # Parse seizure annotations
        summary_file = os.path.join(subject_dir, f"{subject}-summary.txt")
        seizure_dict = parse_seizure_annotations(summary_file)
        
        # Get EDF files
        edf_files = sorted([f for f in os.listdir(subject_dir) if f.endswith('.edf')])
        edf_files = edf_files[:max_files_per_subject]  # Limit number of files
        
        for edf_file in edf_files:
            file_path = os.path.join(subject_dir, edf_file)
            print(f"  Loading: {edf_file}")
            
            # Load EEG data
            signals, channel_names, sample_freq = load_edf_file(file_path)
            
            if signals is None:
                continue
            
            # Create sample-level labels
            n_samples = signals.shape[1]
            labels = np.zeros(n_samples)
            
            # Mark seizure periods
            if edf_file in seizure_dict:
                for seizure in seizure_dict[edf_file]:
                    if 'start' in seizure and 'end' in seizure:
                        start_sample = int(seizure['start'] * sample_freq)
                        end_sample = int(seizure['end'] * sample_freq)
                        labels[start_sample:end_sample] = 1
            
            # Create segments
            segments, segment_labels = create_segments(signals, labels)
            
            all_segments.append(segments)
            all_labels.append(segment_labels)
            
            print(f"    Created {len(segments)} segments ({np.sum(segment_labels)} seizures)")
    
    # Concatenate all segments
    X = np.concatenate(all_segments, axis=0)
    y = np.concatenate(all_labels, axis=0)
    
    print(f"\nTotal segments: {len(X)}")
    print(f"Seizure segments: {np.sum(y)} ({100*np.sum(y)/len(y):.2f}%)")
    print(f"Non-seizure segments: {len(y) - np.sum(y)} ({100*(len(y)-np.sum(y))/len(y):.2f}%)")
    
    return X, y


def preprocess_data(data_dir, test_size=0.2, random_state=42):
    """
    Complete data preprocessing pipeline for CHB-MIT dataset.
    
    Args:
        data_dir (str): Root directory of the CHB-MIT dataset
        test_size (float): Proportion of data to use for testing
        random_state (int): Random seed for reproducibility
        
    Returns:
        tuple: (X_train, X_test, y_train, y_test)
               X shape: (samples, time_steps, channels)
               y shape: (samples, num_classes)
    """
    print("="*60)
    print("CHB-MIT EPILEPTIC SEIZURE DETECTION - DATA PREPROCESSING")
    print("="*60)
    
    # Load data (start with a few subjects for demonstration)
    subjects = ['chb01', 'chb02', 'chb03']
    X, y = load_chb_mit_data(data_dir, subjects=subjects, max_files_per_subject=10)
    
    # Handle class imbalance - balance the dataset
    print("\n" + "="*60)
    print("Balancing dataset...")
    
    seizure_indices = np.where(y == 1)[0]
    non_seizure_indices = np.where(y == 0)[0]
    
    # Downsample majority class
    n_seizure = len(seizure_indices)
    n_non_seizure = min(len(non_seizure_indices), n_seizure * 3)  # Keep 3:1 ratio
    
    non_seizure_indices = np.random.choice(non_seizure_indices, n_non_seizure, replace=False)
    
    # Combine indices
    balanced_indices = np.concatenate([seizure_indices, non_seizure_indices])
    np.random.shuffle(balanced_indices)
    
    X = X[balanced_indices]
    y = y[balanced_indices]
    
    print(f"Balanced dataset size: {len(X)}")
    print(f"Seizure segments: {np.sum(y)} ({100*np.sum(y)/len(y):.2f}%)")
    print(f"Non-seizure segments: {len(y) - np.sum(y)} ({100*(len(y)-np.sum(y))/len(y):.2f}%)")
    
    # Normalize features using StandardScaler
    print("\n" + "="*60)
    print("Normalizing features...")
    
    n_samples, n_timesteps, n_channels = X.shape
    
    # Reshape for scaling: (samples * timesteps, channels)
    X_reshaped = X.reshape(-1, n_channels)
    
    # Fit and transform
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_reshaped)
    
    # Reshape back to 3D: (samples, timesteps, channels)
    X = X_scaled.reshape(n_samples, n_timesteps, n_channels)
    
    print(f"Data shape after normalization: {X.shape}")
    
    # Split into training and testing sets with stratification
    print("\n" + "="*60)
    print("Splitting data into train and test sets...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, 
        test_size=test_size, 
        random_state=random_state,
        stratify=y
    )
    
    print(f"Training set size: {len(X_train)} ({100*len(X_train)/(len(X_train)+len(X_test)):.1f}%)")
    print(f"Test set size: {len(X_test)} ({100*len(X_test)/(len(X_train)+len(X_test)):.1f}%)")
    
    # Convert labels to categorical format
    print("\n" + "="*60)
    print("Converting labels to categorical format...")
    
    y_train_cat = to_categorical(y_train, num_classes=2)
    y_test_cat = to_categorical(y_test, num_classes=2)
    
    print(f"y_train shape: {y_train_cat.shape}")
    print(f"y_test shape: {y_test_cat.shape}")
    
    print("\n" + "="*60)
    print("Data preprocessing completed successfully!")
    print("="*60 + "\n")
    
    return X_train, X_test, y_train_cat, y_test_cat


if __name__ == "__main__":
    # Example usage
    data_dir = "/Users/tharun/Desktop/chb_mit_eplipesy/chb-mit-scalp-eeg-database-1.0.0"
    X_train, X_test, y_train, y_test = preprocess_data(data_dir)
    
    print(f"Final shapes:")
    print(f"X_train: {X_train.shape}")
    print(f"X_test: {X_test.shape}")
    print(f"y_train: {y_train.shape}")
    print(f"y_test: {y_test.shape}")
