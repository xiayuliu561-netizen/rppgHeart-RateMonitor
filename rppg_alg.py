import numpy as np
from scipy.signal import butter, filtfilt


def butter_bandpass(sig, lowcut, highcut, fs, order=2):
    sig = np.asarray(sig, dtype=float).reshape(-1)
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype="band")
    return filtfilt(b, a, sig)


def POS(C, fps):
    """Compute the POS rPPG signal from RGB traces shaped as (3, frames)."""
    C = np.asarray(C, dtype=float)
    if C.ndim != 2 or C.shape[0] != 3:
        raise ValueError("POS expects RGB data shaped as (3, frames).")
    if fps <= 0:
        raise ValueError("FPS must be positive.")
    if not np.isfinite(C).all():
        raise ValueError("RGB signal contains NaN or infinite values.")

    window_len = int(round(1.6 * fps))
    num_frames = C.shape[1]
    if num_frames == 0:
        raise ValueError("RGB signal is empty.")
    if num_frames < window_len:
        raise ValueError(
            f"RGB signal is too short for POS: {num_frames} frames, need {window_len}."
        )

    result = np.zeros(num_frames)
    eps = 1e-8

    for n in range(window_len, num_frames + 1):
        start = n - window_len
        block = C[:, start:n]
        mean_rgb = np.mean(block, axis=1, keepdims=True)
        if np.any(np.abs(mean_rgb) < eps):
            continue

        normalized = block / mean_rgb - 1
        projected = np.array([[0, 1, -1], [-2, 1, 1]]) @ normalized
        std_0 = np.std(projected[0])
        std_1 = np.std(projected[1])
        if std_0 < eps or std_1 < eps:
            continue

        pulse = projected[0] + (std_0 / std_1) * projected[1]
        pulse_std = np.std(pulse)
        if pulse_std < eps:
            continue

        result[start:n] += (pulse - np.mean(pulse)) / pulse_std

    if np.std(result) < eps:
        raise ValueError("POS produced a near-zero signal.")
    return result
