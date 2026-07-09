import numpy as np
from scipy.fft import fft
from scipy import signal
from scipy.signal import butter, filtfilt


def _as_finite_1d(sig):
    arr = np.asarray(sig, dtype=float).reshape(-1)
    if arr.size == 0:
        raise ValueError("Signal is empty.")
    if not np.isfinite(arr).all():
        raise ValueError("Signal contains NaN or infinite values.")
    return arr


def butter_bandpass(sig, lowcut, highcut, fs, order=2):
    sig = _as_finite_1d(sig)
    if fs <= 0:
        raise ValueError("Sampling rate must be positive.")
    if not 0 < lowcut < highcut < fs / 2:
        raise ValueError(
            f"Invalid bandpass range: low={lowcut}, high={highcut}, fs={fs}."
        )

    nyq = 0.5 * fs
    b, a = butter(order, [lowcut / nyq, highcut / nyq], btype="band")
    min_len = 3 * max(len(a), len(b))
    if sig.size <= min_len:
        raise ValueError(
            f"Signal is too short for bandpass filtering: {sig.size} samples."
        )
    return filtfilt(b, a, sig)


def estimate_rate_fft(sig, fs, low_hz, high_hz, harmonics_removal=True):
    """Estimate the dominant rate in bpm and return the full one-sided spectrum."""
    sig = _as_finite_1d(sig)
    if fs <= 0:
        raise ValueError("Sampling rate must be positive.")
    if not 0 < low_hz < high_hz < fs / 2:
        raise ValueError(
            f"Invalid frequency range: low={low_hz}, high={high_hz}, fs={fs}."
        )
    if sig.size < 4:
        raise ValueError("Signal is too short for FFT rate estimation.")

    centered = sig - np.mean(sig)
    if np.std(centered) < 1e-12:
        raise ValueError("Signal has near-zero variance.")

    windowed = centered * signal.windows.hann(centered.size)
    spectrum = np.abs(fft(windowed))
    freqs = np.arange(centered.size) / centered.size * fs

    half = centered.size // 2 + 1
    spectrum_half = spectrum[:half]
    freqs_half = freqs[:half]
    bpm_axis = freqs_half * 60

    band_mask = (freqs_half >= low_hz) & (freqs_half <= high_hz)
    if not np.any(band_mask):
        raise ValueError("No FFT bins fall inside the requested frequency range.")

    band_indices = np.flatnonzero(band_mask)
    band_spectrum = spectrum_half[band_indices]
    if not np.isfinite(band_spectrum).all() or np.max(band_spectrum) <= 0:
        raise ValueError("No usable spectral energy in the requested range.")

    peak_idx, _ = signal.find_peaks(band_spectrum)
    if peak_idx.size == 0:
        chosen_idx = band_indices[int(np.argmax(band_spectrum))]
        return freqs_half[chosen_idx] * 60, spectrum_half, bpm_axis

    peak_indices = band_indices[peak_idx]
    peak_order = np.argsort(spectrum_half[peak_indices])[::-1]
    primary_idx = peak_indices[peak_order[0]]
    primary_bpm = freqs_half[primary_idx] * 60

    if harmonics_removal and peak_order.size > 1:
        secondary_idx = peak_indices[peak_order[1]]
        secondary_bpm = freqs_half[secondary_idx] * 60
        if abs(primary_bpm - 2 * secondary_bpm) < 10:
            return secondary_bpm, spectrum_half, bpm_axis

    return primary_bpm, spectrum_half, bpm_axis


def hr_fft(sig, fs, harmonics_removal=True):
    return estimate_rate_fft(sig, fs, 0.6, 4.0, harmonics_removal)


def calculate_dynamic_hr_trace(clean_sig, fs, window_size=8, step_size=0.5):
    clean_sig = _as_finite_1d(clean_sig)
    w_len = int(window_size * fs)
    step = max(1, int(step_size * fs))
    if w_len <= 0 or clean_sig.size < w_len:
        return np.array([]), np.array([])

    predicted_hrs = []
    time_stamps = []
    last_hr = None
    alpha = 0.7
    jump_limit = 12

    for i in range(0, clean_sig.size - w_len + 1, step):
        segment = clean_sig[i : i + w_len]
        try:
            current_hr, spectrum, bpm_axis = hr_fft(segment, fs, harmonics_removal=False)
        except ValueError:
            current_hr = last_hr if last_hr is not None else np.nan

        if last_hr is not None and np.isfinite(current_hr):
            if abs(current_hr - last_hr) < jump_limit:
                current_hr = alpha * last_hr + (1 - alpha) * current_hr
            else:
                current_hr = 0.9 * last_hr + 0.1 * current_hr

        if np.isfinite(current_hr):
            last_hr = current_hr

        predicted_hrs.append(current_hr)
        time_stamps.append((i + w_len / 2) / fs)

    return np.array(time_stamps), np.array(predicted_hrs)


def normalize(x):
    x = _as_finite_1d(x)
    std = np.std(x)
    if std < 1e-12:
        return np.zeros_like(x)
    return (x - np.mean(x)) / std
