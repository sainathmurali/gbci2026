
import numpy as np
import mne
from mne.preprocessing import ICA
from mne_icalabel import label_components
from pyprep import NoisyChannels
from asrpy import ASR
from scipy.signal import detrend

def channelRenaming(raw):
    """Rename channels to 10-20 system."""
    print("Renaming channels to 10-20 system...")
    topoplot_mapping = {
        1: "Fp1", 33: "Fpz", 34: "Fp2", 2: "AF7", 3: "AF3", 37: "AFz", 36: "AF4", 35: "AF8",
        7: "F7", 6: "F5", 5: "F3", 4: "F1", 38: "Fz", 39: "F2", 40: "F4", 41: "F6", 42: "F8",
        8: "FT7", 9: "FC5", 10: "FC3", 11: "FC1", 47: "FCz", 46: "FC2", 45: "FC4", 44: "FC6", 43: "FT8",
        15: "T7", 14: "C5", 13: "C3", 12: "C1", 48: "Cz", 49: "C2", 50: "C4", 51: "C6", 52: "T8",
        16: "TP7", 17: "CP5", 18: "CP3", 19: "CP1", 32: "CPz", 56: "CP2", 55: "CP4", 54: "CP6", 53: "TP8",
        23: "P7", 22: "P5", 21: "P3", 20: "P1", 31: "Pz", 57: "P2", 58: "P4", 59: "P6", 60: "P8",
        24: "P9", 25: "PO7", 26: "PO3", 30: "POz", 63: "PO4", 62: "PO8", 61: "P10", 27: "O1", 29: "Oz", 64: "O2", 28: "Iz"
    }
    topoplot_mapping_1 = {f'CH{i}': v for i, v in topoplot_mapping.items()}
    raw.rename_channels(topoplot_mapping_1)
    print("Channel renaming completed.")
    return raw

def linear_detrend(data):
    """Apply linear detrending to EEG data."""
    return detrend(data, axis=-1, type='linear')

def preprocess_raw(raw, nchannels=64):
    """Preprocess raw EEG data with validation and error handling."""
    print("Starting preprocessing...")
    data = raw.get_data()
    print(f"Initial data shape: {data.shape}")
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"Invalid initial data shape: {data.shape} (empty data)")
    
    print("Dropping extra channels...")
    try:
        raw.drop_channels(['CH65', 'CH66', 'CH67', 'CH68'])
    except ValueError as e:
        print(f"Warning: Some channels to drop not found: {e}")
    

    print(f"Data shape after dropping channels: {raw.get_data().shape}")
    
    print("Applying DC offset correction...")
    raw._data -= np.mean(raw._data, axis=1, keepdims=True)
    
    print("Applying linear detrending...")
    raw.apply_function(linear_detrend, picks='eeg')
    
    print("Applying notch filter and band-pass filter...")
    raw.notch_filter(60, picks='eeg').filter(l_freq=0.1, h_freq=50)
    print(f"Data shape after filtering: {raw.get_data().shape}")
    
    print("Setting 10-20 montage...")
    montage = mne.channels.make_standard_montage('standard_1020')
    raw = channelRenaming(raw)
    try:
        raw.set_montage(montage)
    except ValueError as e:
        print(f"Montage warning: {e}")
    
    print("Detecting noisy channels with RANSAC...")
    nd = NoisyChannels(raw, random_state=1337)
    bad_channels = nd.find_all_bads(channel_wise=True, max_chunk_size=1)
    if bad_channels:
        print(f"Found bad channels: {bad_channels}")
        raw.info['bads'].extend(bad_channels)
    else:
        print("No bad channels detected.")
    
    if len(raw.info['bads']) >= len(raw.ch_names):
        raise ValueError(f"All channels marked as bad: {raw.info['bads']}. Cannot proceed.")
    
    print("Applying Artifact Subspace Reconstruction (ASR)...")
    sfreq = raw.info['sfreq']
    blocksize = int(sfreq * 2)  # force 2s blocks
    try:
        asr = ASR(sfreq=sfreq, blocksize=blocksize)
        asr.fit(raw)
        raw = asr.transform(raw)
        print("ASR completed.")
    except Exception as e:
        print(f"ASR failed: {str(e)}")
        raise
    
    print("Applying ICA for artifact removal...")
    try:
        ic = ICA(n_components=min(nchannels, raw.get_data().shape[0]), method='infomax', max_iter=500, random_state=42)
        ic.fit(raw)
        labels = label_components(raw, ic, 'iclabel')
        artifact_components = [i for i, (prob, label) in enumerate(zip(labels['y_pred_proba'], labels['labels']))
                              if prob >= 0.9 and prob <= 1 and label in ['muscle', 'eye']]
        print(f"Identified artifact components: {artifact_components}")
        
        if artifact_components:
            print(f"Removing {len(artifact_components)} artifact components from ICA...")
            ic.exclude = artifact_components
            raw = ic.apply(raw)
            print("Artifact components removed.")
        else:
            print("No artifact components to remove.")
    except Exception as e:
        print(f"ICA failed or skipped: {e}")
    
    print("Interpolating bad channels...")
    raw.interpolate_bads()
    
    print("Applying average reference...")
    raw.set_eeg_reference('average')
    
    print("Preprocessing completed.")
    return raw
