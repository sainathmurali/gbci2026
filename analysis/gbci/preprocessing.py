"""Corrected offline preprocessing example; differs from historical checkpoints.

Explicit units, PyPREP get_bads(), current ICLabel names, rank-adaptive ICA.
FIR zero-phase processing: use for offline reproduction, not a streaming loop.
"""
import numpy as np
import mne
from scipy.signal import detrend
from pyprep import NoisyChannels
from asrpy import ASR
from mne.preprocessing import ICA
from mne_icalabel import label_components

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

def preprocess_calibration(eeg, sfreq, input_unit):
    """Offline/calibration example; NOT a live per-window processing loop."""
    samples = np.asarray(eeg, dtype=float)
    if samples.ndim != 2 or samples.shape[0] not in (64, 68):
        raise ValueError('Expected [64 or 68 channels, samples]')
    if not np.isfinite(samples).all() or samples.shape[1] == 0:
        raise ValueError('Calibration input must be finite and nonempty')
    if not np.isfinite(sfreq) or sfreq <= 120:
        raise ValueError('This 60-Hz-notch example requires sfreq > 120 Hz')
    scales = {'V': 1.0, 'uV': 1e-6}
    if input_unit not in scales:
        raise ValueError('Declare input_unit as V or uV')

    names = [f'CH{i+1}' for i in range(samples.shape[0])]
    info = mne.create_info(names, sfreq=sfreq, ch_types='eeg')
    raw = mne.io.RawArray(samples * scales[input_unit], info, verbose=False)
    extras = [name for name in ('CH65', 'CH66', 'CH67', 'CH68')
              if name in raw.ch_names]
    if extras:
        raw.drop_channels(extras)

    raw.apply_function(lambda x: x - x.mean(), picks='eeg')
    raw.apply_function(lambda x: detrend(x, type='linear'), picks='eeg')
    raw.notch_filter(60, picks='eeg', verbose=False)
    raw.filter(0.1, 50, picks='eeg', verbose=False)
    raw = channelRenaming(raw)
    raw.set_montage(mne.channels.make_standard_montage('standard_1020'))

    detector = NoisyChannels(raw, random_state=1337)
    detector.find_all_bads(channel_wise=True, max_chunk_size=1)
    bad_names = sorted(set(raw.info['bads']).union(detector.get_bads()))
    raw.info['bads'] = bad_names
    good_names = [name for name in raw.ch_names if name not in bad_names]
    if len(good_names) < 2:
        raise ValueError('Too few usable channels to continue')

    # Use exactly the same named channel subset for ASR fitting and application.
    asr = ASR(sfreq=sfreq, cutoff=20,
              blocksize=int(sfreq * 2), method='euclid')
    asr.fit(raw, picks=good_names)
    raw = asr.transform(raw, picks=good_names)

    # This rank-adaptive choice is an explicit change from the legacy request.
    ica = ICA(n_components=None, method='infomax',
              max_iter=500, random_state=42)
    ica.fit(raw, picks=good_names)
    labels = label_components(raw, ica, method='iclabel')
    artifact_labels = {'muscle artifact', 'eye blink'}
    excluded = [i for i, (probability, label) in enumerate(
        zip(labels['y_pred_proba'], labels['labels']))
        if probability >= 0.9 and label in artifact_labels]
    ica.exclude = excluded
    raw = ica.apply(raw)

    if bad_names:
        raw.interpolate_bads(reset_bads=True)
    raw.set_eeg_reference('average', verbose=False)
    if not np.isfinite(raw.get_data()).all():
        raise ValueError('Preprocessing produced non-finite data')

    record = dict(
        input_unit=input_unit, sfreq=float(sfreq),
        channel_order=list(raw.ch_names), bad_channels=bad_names,
        asr_channel_order=good_names, excluded_ica_components=excluded,
        ica_labels=list(labels['labels']),
        ica_probabilities=np.asarray(labels['y_pred_proba']).tolist(),
    )
    return raw, asr, ica, record
