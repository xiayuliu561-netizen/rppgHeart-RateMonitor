import base64
import os
import subprocess
import uuid
from io import BytesIO

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy import signal
from flask import Flask, render_template, request
from werkzeug.utils import secure_filename

from rppg_alg import POS
from utils_sig import (
    butter_bandpass,
    calculate_dynamic_hr_trace,
    estimate_rate_fft,
    hr_fft,
    normalize,
)
from video2rgb import video2rgb


ALLOWED_EXTENSIONS = {"avi", "mp4", "mov"}
MAX_UPLOAD_MB = 250
UPLOAD_FOLDER = "uploads"
VIDEO_FOLDER = os.path.join("static", "videos")
LANDMARKS_FOLDER = "landmarks"

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_MB * 1024 * 1024
app.static_folder = "static"

for folder in (UPLOAD_FOLDER, VIDEO_FOLDER, LANDMARKS_FOLDER):
    os.makedirs(folder, exist_ok=True)


def _allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def _cleanup_paths(*paths):
    for path in paths:
        if path and os.path.exists(path):
            try:
                os.remove(path)
            except OSError:
                pass


def _cleanup_openface_outputs(video_path, landmark_path):
    base, _ = os.path.splitext(landmark_path)
    _cleanup_paths(
        landmark_path,
        video_path + ".bbox",
        video_path + ".pose",
        base + "_of_details.txt",
        base + "_of_details.yaml",
    )


def _plot_to_base64(x, y, color, xlim=None, grid=False):
    plt.figure(figsize=(12, 4))
    ax = plt.gca()
    plt.plot(x, y, linewidth=2, color=color)
    if xlim:
        plt.xlim(xlim)
    if grid:
        plt.grid(True, color="#444444", linestyle="--")
    for spine in ax.spines.values():
        spine.set_color("#cccccc")
    ax.tick_params(axis="x", colors="#cccccc")
    ax.tick_params(axis="y", colors="#cccccc")
    ax.set_facecolor("#0c0e12")

    img = BytesIO()
    plt.savefig(img, format="png", transparent=True)
    plt.close()
    img.seek(0)
    return base64.b64encode(img.getvalue()).decode("utf-8")


def _estimate_hrv_spectrum(cardiac_signal, fs):
    peaks, _ = signal.find_peaks(
        normalize(cardiac_signal), distance=max(1, int(0.35 * fs)), prominence=0.2
    )
    if peaks.size < 4:
        return None, None, None

    beat_times = peaks / fs
    intervals = np.diff(beat_times)
    valid = (intervals >= 0.3) & (intervals <= 2.0)
    intervals = intervals[valid]
    if intervals.size < 3:
        return None, None, None

    interval_times = beat_times[1:][valid]
    resample_fs = 4.0
    uniform_times = np.arange(interval_times[0], interval_times[-1], 1 / resample_fs)
    if uniform_times.size < 8:
        return None, None, intervals

    interpolated = np.interp(uniform_times, interval_times, intervals)
    interpolated = interpolated - np.mean(interpolated)
    frequencies, power = signal.periodogram(interpolated, fs=resample_fs)
    mask = (frequencies >= 0.01) & (frequencies <= 0.5)
    if not np.any(mask):
        return None, None, intervals
    return frequencies[mask], power[mask], intervals


def run_openface(video_path, landmark_path):
    feature_extraction_exe = os.path.join(".", "openface", "FeatureExtraction.exe")
    if not os.path.exists(feature_extraction_exe):
        raise FileNotFoundError(
            f"OpenFace executable not found: {feature_extraction_exe}"
        )

    cmd = [
        feature_extraction_exe,
        "-f",
        video_path,
        "-out_dir",
        os.path.dirname(landmark_path),
        "-2Dfp",
    ]
    try:
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        if result.stdout:
            print(f"OpenFace stdout: {result.stdout}")
        if result.stderr:
            print(f"OpenFace stderr: {result.stderr}")
    except subprocess.CalledProcessError as e:
        _cleanup_openface_outputs(video_path, landmark_path)
        raise RuntimeError(f"OpenFace failed: {e.stderr or e.stdout}") from e

    if not os.path.exists(landmark_path):
        _cleanup_openface_outputs(video_path, landmark_path)
        raise FileNotFoundError(
            f"OpenFace did not generate landmark file: {landmark_path}"
        )


def generate_plots(video_path):
    video_base_name = os.path.splitext(os.path.basename(video_path))[0]
    landmark_path = os.path.join(LANDMARKS_FOLDER, f"{video_base_name}.csv")

    try:
        run_openface(video_path, landmark_path)
        rgb_sig, video_fs = video2rgb(video_path, landmark_path, return_fps=True)

        rppg = POS(rgb_sig.T, video_fs)
        rppg_cardiac = butter_bandpass(rppg, 0.6, min(4.0, video_fs / 2 - 0.1), video_fs)
        rppg_respiration = butter_bandpass(rppg, 0.1, min(0.5, video_fs / 2 - 0.1), video_fs)

        timeline = np.arange(len(rppg_cardiac)) / video_fs
        waveform_base64 = _plot_to_base64(
            timeline, normalize(rppg_cardiac), color="blue"
        )

        average_heart_rate, sig_f, x_hr = hr_fft(
            rppg_cardiac, video_fs, harmonics_removal=False
        )
        spectrum_base64 = _plot_to_base64(
            x_hr, sig_f, color="red", xlim=[40, 240], grid=True
        )

        respiration_waveform_base64 = _plot_to_base64(
            np.arange(len(rppg_respiration)) / video_fs,
            normalize(rppg_respiration),
            color="green",
        )

        average_respiration_rate, _, _ = estimate_rate_fft(
            rppg_respiration, video_fs, 0.1, 0.5, harmonics_removal=False
        )

        time_stamps, hr_trace = calculate_dynamic_hr_trace(
            rppg_cardiac, video_fs, window_size=8, step_size=1
        )
        finite_hr = hr_trace[np.isfinite(hr_trace)]
        if finite_hr.size:
            max_hr = int(round(np.max(finite_hr)))
            min_hr = int(round(np.min(finite_hr)))
        else:
            max_hr = int(round(average_heart_rate))
            min_hr = int(round(average_heart_rate))

        hrv_freqs, hrv_power, intervals = _estimate_hrv_spectrum(rppg_cardiac, video_fs)
        if hrv_freqs is not None and hrv_power is not None:
            hrv_spectrum_base64 = _plot_to_base64(
                hrv_freqs, hrv_power, color="purple", xlim=[0, 0.5], grid=True
            )
        else:
            hrv_spectrum_base64 = None

        average_heart_interval_ms = None
        if intervals is not None and len(intervals):
            average_heart_interval_ms = round(float(np.mean(intervals) * 1000), 2)
        elif average_heart_rate > 0:
            average_heart_interval_ms = round((60 / average_heart_rate) * 1000, 2)

        # The current pipeline estimates one respiration value for the full signal.
        max_respiration_rate = int(round(average_respiration_rate))
        min_respiration_rate = int(round(average_respiration_rate))

        return (
            waveform_base64,
            spectrum_base64,
            respiration_waveform_base64,
            hrv_spectrum_base64,
            float(average_heart_rate),
            max_hr,
            min_hr,
            int(round(average_respiration_rate)),
            max_respiration_rate,
            min_respiration_rate,
            average_heart_interval_ms,
        )
    finally:
        _cleanup_openface_outputs(video_path, landmark_path)


def _render_index(**kwargs):
    defaults = {
        "waveform_data": None,
        "spectrum_data": None,
        "respiration_waveform_data": None,
        "hrv_spectrum_data": None,
        "mp4_filename": None,
        "average_heart_rate": None,
        "max_heart_rate": None,
        "min_heart_rate": None,
        "average_respiration_rate": None,
        "max_respiration_rate": None,
        "min_respiration_rate": None,
        "average_heart_interval_ms": None,
    }
    defaults.update(kwargs)
    return render_template("index.html", **defaults)


@app.route("/")
def index():
    return _render_index()


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return "No file received.", 400

    file = request.files["file"]
    if file.filename == "":
        return "No file selected.", 400
    if not _allowed_file(file.filename):
        return "Only AVI, MP4, and MOV files are supported.", 400

    safe_name = secure_filename(file.filename)
    ext = safe_name.rsplit(".", 1)[1].lower()
    job_id = uuid.uuid4().hex
    temp_video_path = os.path.join(app.config["UPLOAD_FOLDER"], f"{job_id}.{ext}")
    mp4_filename = f"{job_id}.mp4"
    mp4_path = os.path.join(VIDEO_FOLDER, mp4_filename)

    try:
        file.save(temp_video_path)

        if ext == "mp4":
            os.replace(temp_video_path, mp4_path)
        else:
            ffmpeg_cmd = [
                "ffmpeg",
                "-y",
                "-i",
                temp_video_path,
                "-c:v",
                "libx264",
                "-preset",
                "fast",
                "-crf",
                "22",
                "-loglevel",
                "error",
                mp4_path,
            ]
            subprocess.run(ffmpeg_cmd, check=True, capture_output=True, text=True)

        (
            waveform_data,
            spectrum_data,
            respiration_waveform_data,
            hrv_spectrum_data,
            average_heart_rate,
            max_heart_rate,
            min_heart_rate,
            average_respiration_rate,
            max_respiration_rate,
            min_respiration_rate,
            average_heart_interval_ms,
        ) = generate_plots(mp4_path)

        return _render_index(
            mp4_filename=mp4_filename,
            waveform_data=waveform_data,
            spectrum_data=spectrum_data,
            respiration_waveform_data=respiration_waveform_data,
            hrv_spectrum_data=hrv_spectrum_data,
            average_heart_rate=average_heart_rate,
            max_heart_rate=max_heart_rate,
            min_heart_rate=min_heart_rate,
            average_respiration_rate=average_respiration_rate,
            max_respiration_rate=max_respiration_rate,
            min_respiration_rate=min_respiration_rate,
            average_heart_interval_ms=average_heart_interval_ms,
        )
    except FileNotFoundError as e:
        _cleanup_paths(temp_video_path, mp4_path)
        return str(e), 500
    except subprocess.CalledProcessError as e:
        _cleanup_paths(temp_video_path, mp4_path)
        return f"Video conversion failed: {e.stderr}", 500
    except Exception as e:
        _cleanup_paths(temp_video_path, mp4_path)
        return f"Analysis failed: {e}", 500
    finally:
        _cleanup_paths(temp_video_path)


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(debug=debug, port=5000)
