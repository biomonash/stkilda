import sys, os, re, random
from pathlib import Path
import numpy as np
import soundfile as sf
from scipy.fft import dct

N_MFCC = 20


def clip_features(logmel):
    """
    Summarises a log-mel spectrogram, shape (n_mels, n_frames), as a 140-number feature vector.
    """
    # MFCCs of the spectrogram as it is: the shape of the spectrum at each moment.
    # Coefficient 0 (overall loudness) is skipped so the features don't depend on volume.
    C_raw = dct(logmel, type=2, axis=0, norm="ortho")[1:1 + N_MFCC]

    # The same MFCCs with each one's average over time removed. This is identical to the old
    # version (subtracting each band's average before the DCT gives the same result), and it
    # describes how the sound CHANGES.
    C = C_raw - C_raw.mean(axis=1, keepdims=True)
    d = np.diff(C, axis=1)

    # Energy of each frame (log-mel back to power, summed over bands), to find the loud moments.
    energy = (10 ** (logmel / 10)).sum(axis=0)
    order = np.argsort(energy)
    loud  = order[-max(1, len(order) // 10):]   # loudest 10% of frames: the main sound
    quiet = order[: len(order) // 2]            # quietest 50%: this window's own background

    return np.concatenate([
        # How the sound changes (the original 100 features)
        C.std(axis=1),
        np.percentile(C, 10, axis=1),
        np.percentile(C, 90, axis=1),
        np.abs(d).mean(axis=1),
        d.std(axis=1),
        # What it sounds like (new)
        C_raw.mean(axis=1),                                   # average spectral shape
        C_raw[:, loud].mean(axis=1) - C_raw[:, quiet].mean(axis=1),   # main sound vs background
    ]).astype(np.float32)