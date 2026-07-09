import os
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rppg_alg import POS
from utils_sig import estimate_rate_fft, hr_fft, normalize
from video2rgb import video2rgb


def test_fft_estimators_handle_single_peak_signals():
    fs = 30
    t = np.arange(300) / fs
    heart = np.sin(2 * np.pi * 1.2 * t)
    respiration = np.sin(2 * np.pi * 0.25 * t)

    heart_bpm, _, _ = hr_fft(heart, fs)
    respiration_bpm, _, _ = estimate_rate_fft(respiration, fs, 0.1, 0.5, False)

    assert heart_bpm == pytest.approx(72, abs=3)
    assert respiration_bpm == pytest.approx(15, abs=3)


def test_normalize_constant_signal_returns_zeros():
    normalized = normalize(np.ones(10))
    assert np.all(normalized == 0)


def test_pos_rejects_constant_signal():
    with pytest.raises(ValueError, match="near-zero"):
        POS(np.ones((3, 60)), 30)


def test_video2rgb_extracts_roi_and_fps(tmp_path):
    video_path = tmp_path / "sample.mp4"
    landmark_path = tmp_path / "sample.csv"

    width, height, fps, frames = 120, 120, 30, 75
    writer = cv2.VideoWriter(
        str(video_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    for idx in range(frames):
        frame = np.full((height, width, 3), (40 + idx % 20, 80, 120), dtype=np.uint8)
        writer.write(frame)
    writer.release()

    rows = []
    for _ in range(frames):
        row = {" success": 1}
        for idx in range(68):
            angle = 2 * np.pi * idx / 68
            row[f" x_{idx}"] = 60 + 25 * np.cos(angle)
            row[f" y_{idx}"] = 60 + 30 * np.sin(angle)
        rows.append(row)
    pd.DataFrame(rows).to_csv(landmark_path, index=False)

    rgb, detected_fps = video2rgb(str(video_path), str(landmark_path), return_fps=True)

    assert rgb.shape == (frames, 3)
    assert detected_fps == pytest.approx(fps, rel=0.1)
    assert np.isfinite(rgb).all()


def test_flask_index_and_empty_upload():
    import app as app_module

    with app_module.app.test_client() as client:
        response = client.get("/")
        assert response.status_code == 200
        assert b"rPPG Heart Rate Analysis" in response.data

        response = client.post("/upload", data={})
        assert response.status_code == 400
