"""Statistics for possibly empty measurement arrays."""

import numpy as np


def mean_std(samples):
    return (samples.mean(), samples.std()) if samples.size else (np.nan, np.nan)
