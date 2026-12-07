
import numpy as np
import mne
from pyriemann.estimation import Covariances
from pyriemann.utils.mean import mean_riemann

def EEGcov(raw):
    """Compute EEG covariance matrix using pre-filtered data."""
    data = raw.get_data()
    if data.shape[0] == 0 or data.shape[1] == 0:
        raise ValueError(f"Invalid data shape for EEGcov: {data.shape} (empty data)")
    data = data[np.newaxis, :, :]
    eegcov = Covariances(estimator='oas').transform(data)
    return eegcov

def compute_mean_covariance(cov_list):
    """Compute geometric mean of Riemannian covariances."""
    if not cov_list:
        return None
    cov_array = np.array(cov_list)
    cov_array = cov_array.reshape(-1, cov_array.shape[-2], cov_array.shape[-1])
    return mean_riemann(cov_array)

def filter_raw_for_band(raw, band_name):
    """Filter raw data based on band name."""
    band_freqs = {
        'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
        'beta': (13, 30), 'gamma': (30, 45), 'broadband': (0.1, 50)
    }
    
    if band_name == 'broadband':
        print("Broadband: skipping band-pass filtering.")
        return raw.copy()
    
    if band_name not in band_freqs:
        raise ValueError(f"Invalid band: {band_name}")

    l_freq, h_freq = band_freqs[band_name]
    return raw.copy().filter(l_freq=l_freq, h_freq=h_freq, fir_design='firwin', verbose=False)

def epoch_data(raw, events=None, tmin=0, tmax=3, duration=3.0, type='fixed'):
    """
    Epoch data either based on events or fixed length.
    
    Args:
        raw: MNE Raw object
        events: Event array (for event-based epoching)
        tmin/tmax: Time window relative to event
        duration: Duration for fixed length epochs
        type: 'event' or 'fixed'
    """
    if type == 'fixed':
         epochs = mne.make_fixed_length_epochs(raw, duration=duration, preload=True, verbose=False)
         return epochs.get_data()
         
    elif type == 'event':
        if events is None:
            raise ValueError("Events required for event-based epoching")
            
        epochs = mne.Epochs(raw, events, {'stimulus': 1}, tmin=tmin, tmax=tmax, baseline=(-0.5, -0.01), preload=True, verbose=False)
        # Note: baseline correction is usually done at Epoch creation if needed, 
        # but here we follow original logic where baseline was separate or None during epoch crop
        return epochs.get_data()
        
    else:
        raise ValueError("Invalid epoch type")
