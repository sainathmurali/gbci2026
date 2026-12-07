
import os
import joblib
import numpy as np
import mne
from scipy.io import loadmat

# --- Checkpoint Management ---

def save_checkpoint(data, filename, checkpoint_dir='data/checkpoints'):
    """Save data to a checkpoint file."""
    print(f"Saving checkpoint to {filename}...")
    os.makedirs(checkpoint_dir, exist_ok=True)
    filepath = os.path.join(checkpoint_dir, filename)
    joblib.dump(data, filepath)
    print(f"Checkpoint saved: {filepath}")

def load_checkpoint(filename, checkpoint_dir='data/checkpoints'):
    """Load data from a checkpoint file if it exists."""
    filepath = os.path.join(checkpoint_dir, filename)
    print(f"Attempting to load checkpoint: {filename}")
    try:
        data = joblib.load(filepath)
        print(f"Checkpoint loaded: {filename}")
        return data
    except FileNotFoundError:
        print(f"Checkpoint not found: {filename}")
        return None

# --- Data Validation ---

def validate_raw(raw, filename, expected_channels=64):
    """Validate that a loaded raw object is a usable MNE Raw instance."""
    if raw is None:
        print(f"Validation failed for {filename}: Raw object is None")
        return False
    if not isinstance(raw, mne.io.BaseRaw):
        print(f"Validation failed for {filename}: Not an MNE Raw object, got type {type(raw)}")
        return False
    data = raw.get_data()
    if data.shape[0] == 0 or data.shape[1] == 0:
        print(f"Validation failed for {filename}: Empty data shape {data.shape}")
        return False
    if data.shape[0] > expected_channels:
        print(f"Validation failed for {filename}: Too many channels ({data.shape[0]} > {expected_channels})")
        return False
    if np.any(np.isnan(data)) or np.any(np.isinf(data)):
        print(f"Validation failed for {filename}: Data contains NaN or Inf values")
        return False
    print(f"Validation passed for {filename}: Raw object with shape {data.shape}")
    return True

# --- MATLAB Data Loading ---

def dict_to_mne_array(mat_dict, data_type, channel_names=None, ch_types='eeg', sfreq=512):
    """Convert MATLAB dictionary to MNE RawArray with validation."""
    print(f"Converting {data_type} data to MNE RawArray...")
    valid_data_types = ['movement_left', 'movement_right', 'imagery_left', 'imagery_right', 'rest']
    if data_type not in valid_data_types:
        raise ValueError(f"data_type must be one of {valid_data_types}")
    
    if data_type not in mat_dict:
        raise ValueError(f"Could not find {data_type} in the MATLAB dictionary")
    
    data = np.squeeze(mat_dict[data_type])
    if data.ndim != 2:
        raise ValueError(f"Expected 2D data for {data_type}, got shape {data.shape}")
    
    n_channels, n_times = data.shape
    if n_channels == 0 or n_times == 0:
        raise ValueError(f"Invalid data shape for {data_type}: {data.shape} (empty data)")
    
    sfreq = float(mat_dict.get('srate', None)) if mat_dict.get('srate') is not None else sfreq
    if sfreq is None:
        raise ValueError("Sampling frequency (srate) not found in the data")
    
    if channel_names is None:
        channel_names = [f'CH{i+1}' for i in range(n_channels)]
    elif len(channel_names) != n_channels:
        raise ValueError(f"Number of channel names ({len(channel_names)}) does not match number of channels ({n_channels})")
    
    if isinstance(ch_types, str):
        ch_types = [ch_types] * n_channels
    elif len(ch_types) != n_channels:
        raise ValueError(f"Number of channel types ({len(ch_types)}) does not match number of channels ({n_channels})")
    
    info = mne.create_info(ch_names=channel_names, sfreq=sfreq, ch_types=ch_types)
    if data.max() < 1:  # Assume microvolts if max value < 1
        data = data * 1e-6  # Convert µV to V
    
    raw = mne.io.RawArray(data, info)
    print(f"Created RawArray for {data_type} with shape {data.shape}")
    return raw
