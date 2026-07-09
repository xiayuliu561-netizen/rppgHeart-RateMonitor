import numpy as np
from scipy.fft import fft
from scipy import signal
from scipy.signal import butter, filtfilt
from rppg_alg import *

def butter_bandpass(sig, lowcut, highcut, fs, order=2):
    sig = np.reshape(sig, -1)
    nyq = 0.5 * fs
    low = lowcut / nyq
    high = highcut / nyq
    b, a = butter(order, [low, high], btype='band')
    
    y = filtfilt(b, a, sig)
    return y


def hr_fft(sig, fs, harmonics_removal=True):
    # get heart rate by FFT
    # return both heart rate and PSD

    sig = sig.reshape(-1)
    sig = sig * signal.windows.hann(sig.shape[0])
    sig_f = np.abs(fft(sig))
    low_idx = np.round(0.6 / fs * sig.shape[0]).astype('int')
    high_idx = np.round(4 / fs * sig.shape[0]).astype('int')
    sig_f_original = sig_f.copy()
    
    sig_f[:low_idx] = 0
    sig_f[high_idx:] = 0

    peak_idx, _ = signal.find_peaks(sig_f)
    sort_idx = np.argsort(sig_f[peak_idx])
    sort_idx = sort_idx[::-1]

    peak_idx1 = peak_idx[sort_idx[0]]
    peak_idx2 = peak_idx[sort_idx[1]]

    f_hr1 = peak_idx1 / sig.shape[0] * fs
    hr1 = f_hr1 * 60

    f_hr2 = peak_idx2 / sig.shape[0] * fs
    hr2 = f_hr2 * 60
    if harmonics_removal:
        if np.abs(hr1-2*hr2)<10:
            hr = hr2
        else:
            hr = hr1
    else:
        hr = hr1

    x_hr = np.arange(len(sig))/len(sig)*fs*60
    return hr, sig_f_original, x_hr


def calculate_dynamic_hr_trace(clean_sig, fs, window_size=8, step_size=0.5):
    """
    【升级版】滑动窗口 + 动态追踪 (Trace)
    创新点：引入历史记忆，解决倍频跳变问题
    """
    n_samples = len(clean_sig)
    w_len = int(window_size * fs)
    step = int(step_size * fs)

    predicted_hrs = []
    time_stamps = []

    # === 记忆变量 ===
    last_hr = None  # 记录上一刻的心率
    alpha = 0.7  # 信任系数：越接近1，越相信历史（曲线越平滑但反应慢）；越接近0，越相信当前（反应快但毛刺多）
    jump_limit = 12  # 允许的最大跳变（BPM）：如果这一秒比上一秒跳了12下，视为异常

    for i in range(0, n_samples - w_len, step):
        # 1. 切片 & 加窗
        segment = clean_sig[i: i + w_len]
        segment = segment * signal.windows.hann(len(segment))

        # 2. FFT
        sig_f = np.abs(fft(segment, n=4096))
        freqs = np.linspace(0, fs, 4096)

        # 3. 限制范围 40-240 BPM
        valid_idx = np.where((freqs >= 0.7) & (freqs <= 4.0))[0]
        valid_spectrum = sig_f[valid_idx]
        valid_freqs = freqs[valid_idx]

        if len(valid_spectrum) == 0:
            predicted_hrs.append(last_hr if last_hr else 0)
            time_stamps.append((i + w_len / 2) / fs)
            continue

        # === 🌟 核心升级：不再只找最大值，而是找所有波峰 ===
        # find_peaks 返回波峰的索引
        peaks, _ = signal.find_peaks(valid_spectrum, height=np.max(valid_spectrum) * 0.3)  # 只看那些高度至少有最高峰30%的小山头

        if len(peaks) == 0:
            # 如果没找到波峰，就用最大值兜底
            current_peak_freq = valid_freqs[np.argmax(valid_spectrum)]
            current_hr = current_peak_freq * 60
        else:
            # 获取所有候选心率
            candidate_hrs = valid_freqs[peaks] * 60
            candidate_energies = valid_spectrum[peaks]

            # 按能量从大到小排序
            sorted_indices = np.argsort(candidate_energies)[::-1]
            best_candidate = candidate_hrs[sorted_indices[0]]  # 默认选最高的

            # === 🕵️‍♂️ 侦探逻辑：选择最合理的那个 ===
            if last_hr is not None:
                # 如果有历史记录，我们要找一个离 last_hr 最近的候选人
                min_dist = 1000
                chosen_hr = best_candidate

                # 遍历前3个能量最高的候选峰 (防止噪音是最高的)
                for idx in sorted_indices[:3]:
                    candidate = candidate_hrs[idx]
                    dist = abs(candidate - last_hr)

                    # 逻辑：如果这个候选人离历史值很近，且能量也不算太小
                    if dist < min_dist:
                        min_dist = dist
                        chosen_hr = candidate

                # 最终决策
                if min_dist < jump_limit:
                    # 如果找到了靠谱的接班人，进行平滑过渡
                    current_hr = alpha * last_hr + (1 - alpha) * chosen_hr
                else:
                    # 如果所有候选人都离得很远（可能是突然运动，或者测量失败）
                    # 策略：稍微相信一点新值，但不要全信，防止飞出去
                    current_hr = 0.9 * last_hr + 0.1 * best_candidate
            else:
                # 第一帧，没得选，只能信能量最高的
                current_hr = best_candidate

        # 更新记忆
        last_hr = current_hr

        predicted_hrs.append(current_hr)
        time_stamps.append((i + w_len / 2) / fs)

    return np.array(time_stamps), np.array(predicted_hrs)
def normalize(x):
    return (x-x.mean())/x.std()

