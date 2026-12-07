"""Read preprocessed FIF streams and reproduce the paper's cue windows."""
from pathlib import Path
import numpy as np
from scipy.io import loadmat


def epochs_for_subject(subject, dataset, preprocessed, band='broadband'):
    import mne
    from .paper import BANDS
    if band not in BANDS:
        raise ValueError('Unknown frequency band')
    bounds = dict(delta=(1,4), theta=(4,8), alpha=(8,13), beta=(13,30), gamma=(30,45))
    eeg = loadmat(Path(dataset)/(subject.lower()+'.mat'), simplify_cells=True)['eeg']
    result = {}
    orders = []
    for label in ('left','right'):
        raw = mne.io.read_raw_fif(Path(preprocessed)/f'{subject}_{label}_raw.fif', preload=True, verbose=False)
        if len(raw.ch_names) != 64 or raw.info['bads']:
            raise ValueError('Expected 64 preprocessed/repaired scalp channels')
        if not np.isclose(raw.info['sfreq'], float(eeg['srate'])):
            raise ValueError('MAT event and FIF sample rates disagree')
        orders.append(raw.ch_names)
        if band != 'broadband':
            raw.filter(*bounds[band], fir_design='firwin', verbose=False)
        event_data = eeg.get('imagery_'+label+'_event', eeg['imagery_event'])
        samples = np.flatnonzero(np.asarray(event_data).ravel()==1)
        events = np.column_stack((samples, np.zeros(len(samples),int), np.ones(len(samples),int)))
        task = mne.Epochs(raw, events, {'stimulus':1}, tmin=-1.99, tmax=5,
                          baseline=(-.5,-.01), preload=True, verbose=False).crop(0,3)
        rest = mne.Epochs(raw, events, {'stimulus':1}, tmin=-1.5, tmax=0,
                          baseline=None, preload=True, verbose=False)
        if not np.array_equal(task.selection, rest.selection):
            raise ValueError('Task/rest retained-event selections differ; resolve pairing explicitly')
        result[label] = (task.get_data(), rest.get_data())
    if orders[0] != orders[1]:
        raise ValueError('Left/right channel orders disagree')
    return result
