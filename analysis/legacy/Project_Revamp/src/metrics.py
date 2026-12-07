
import numpy as np
import pyriemann
from pyriemann.classification import class_distinctiveness
from pyriemann.utils.distance import distance
from pyriemann.utils.mean import mean_riemann

def calculate_distinctiveness(class_A_covs, class_B_covs):
    """
    Calculate Riemannian class distinctiveness between two sets of covariance matrices.
    """
    try:
        if class_A_covs is None or class_B_covs is None:
            return np.nan
            
        # Ensure 3D (N, C, C)
        if class_A_covs.ndim == 2: class_A_covs = class_A_covs[np.newaxis, :, :]
        if class_B_covs.ndim == 2: class_B_covs = class_B_covs[np.newaxis, :, :]
        
        X = np.vstack((class_A_covs, class_B_covs))
        y = np.concatenate((np.zeros(len(class_A_covs)), np.ones(len(class_B_covs))))
        
        return float(class_distinctiveness(X, y))
    except Exception as e:
        print(f"Distinctiveness calculation failed: {e}")
        return np.nan

def calculate_stability(covs):
    """
    Calculate stability metric (inverse of mean distance to mean).
    """
    try:
        if covs is None or len(covs) < 2:
            return np.nan
            
        mean_cov = mean_riemann(covs)
        distances = distance(covs, mean_cov)
        sigma = np.mean(distances)
        return float(1 / (1 + sigma))
    except Exception as e:
        print(f"Stability calculation failed: {e}")
        return np.nan
