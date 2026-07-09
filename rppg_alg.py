import numpy as np
from scipy.signal import butter, filtfilt
import h5py

def butter_bandpass(sig, lowcut, highcut, fs, order=2):
    sig = np.reshape(sig, -1)
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    
    y = filtfilt(b, a, sig)
    return y

def POS(C, fps):
# C: spatial average RPG signal, shape (3, N)
    l = np.round(1.6*fps).astype('int') # window size
    N = C.shape[1] # the number of frame
    H = np.zeros(N) # fianl rppg signal
    
    for n in range(N+1):
        m = n - l
        if m >= 0:
            Cn = C[:,m:n] / np.mean(C[:,m:n], 1, keepdims=True) - 1 # temporal normalization in the block
            S = np.array([[0, 1, -1], [-2, 1, 1]]) @ Cn # pojected to the plane orthogonal to the temporal normalized skin
            h = S[0,:] + np.std(S[0,:]) / np.std(S[1,:]) * S[1,:] # tunning
            H[m:n] = H[m:n] + (h - np.mean(h)) / np.std(h) # overlap-add
    return H