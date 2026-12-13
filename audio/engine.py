import os
import numpy as np
import scipy.io.wavfile
def load_wav(filepath):
    fs, raw_data = scipy.io.wavfile.read(filepath)

    if raw_data.dtype == np.int16:
        data = raw_data.astype(np.float32)
        data /= 32768.0 
    elif raw_data.dtype == np.int32:
        data = raw_data.astype(np.float32) 
        data /= 2147483648.0
    elif raw_data.dtype == np.uint8:
        data = raw_data.astype(np.float32)
        data = (data - 128.0)/ 128.0
    elif raw_data.dtype in (np.float32, np.float64): 
        data = raw_data.astype(np.float32)
    else: 
        raise ValueError(f"Chưa hỗ trợ kiểu dữ liệu: {raw_data.dtype}")
    return fs, data
    
def save_wav(filepath, fs, data):
    clipped = np.clip(data, -1.0, 1.0)
    clipped *= 32767.0
    clipped = clipped.astype(np.int16)
    scipy.io.wavfile.write(filepath, fs, clipped)

