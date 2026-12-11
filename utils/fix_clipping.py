import scipy
import numpy as np
from pathlib import Path
import os
import argparse

def get_reconstruction(data):
    # boolean array where starts[i] is True if data[i] > 10000 and data[i+1] < -30000
    starts = (data[:-1]>10000) & (data[1:]<-30000)
    
    # convert to index representation
    starts = np.where(starts)[0]
    
    # for each detected overflow start, figure out where the overflow region ends
    ends = np.zeros_like(starts)
    for i, s in enumerate(starts):
        for j in range(s+1, len(data)):
            if data[j] > -15000:
                break
        
        ends[i] = j
    
    # overwrite the overflow values with the large positive clipped value it should've been recorded as
    reconstruction = data.copy()
    for s, e in zip(starts, ends):
        reconstruction[s+1:e] = np.iinfo(np.int16).max

    return reconstruction


def fix_audio(filepath):
    rate, data = scipy.io.wavfile.read(filepath)
    
    reconstruction = get_reconstruction(data)

    path_prefix = Path(filepath).parent
    filename = Path(filepath).name
    new_filename = "fixed_" + filename # change this if you want a different output filename
    new_filepath = os.path.join(path_prefix, new_filename)
    
    scipy.io.wavfile.write(new_filepath, rate, reconstruction)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("filepath")
    args = parser.parse_args()

    fix_audio(args.filepath)