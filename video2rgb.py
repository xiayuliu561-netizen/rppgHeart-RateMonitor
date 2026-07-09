import cv2
import numpy as np
import pandas as pd


FACE_OUTLINE_IDX = list(range(17))
CHEEK_MOUTH_IDX = [
    0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16,
    45, 46, 47, 42, 35, 54, 55, 56, 57, 58, 59, 48, 31, 39, 40, 41, 36,
]
FOREHEAD_IDX = [17, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 26]


def _landmark_columns_exist(landmark):
    required = [" success"]
    required.extend(f" x_{idx}" for idx in range(68))
    required.extend(f" y_{idx}" for idx in range(68))
    missing = [col for col in required if col not in landmark.columns]
    if missing:
        raise ValueError(f"Landmark file is missing columns: {missing[:5]}")


def _extract_landmarks(row):
    lm_x = np.array([row[f" x_{idx}"] for idx in range(68)], dtype=float)
    lm_y = np.array([row[f" y_{idx}"] for idx in range(68)], dtype=float)
    if not np.isfinite(lm_x).all() or not np.isfinite(lm_y).all():
        raise ValueError("Landmark file contains invalid coordinates.")
    return lm_x, lm_y


def _mean_rgb(frame, roi_points):
    mask = np.zeros(frame.shape[:2], dtype=np.uint8)
    cv2.fillPoly(mask, [roi_points.astype(np.int32)], 1)
    count = int(np.count_nonzero(mask))
    if count == 0:
        return None
    return frame[mask.astype(bool)].mean(axis=0)


def _build_roi_points(lm_x, lm_y, y_range_ext):
    lower_face = np.array([lm_x[CHEEK_MOUTH_IDX], lm_y[CHEEK_MOUTH_IDX]], dtype=float).T

    forehead_x = lm_x[FOREHEAD_IDX].copy()
    forehead_y = lm_y[FOREHEAD_IDX].copy()
    forehead_y[0] -= y_range_ext * 1.2
    forehead_y[-1] -= y_range_ext * 1.2
    forehead = np.array([forehead_x, forehead_y], dtype=float).T

    return lower_face, forehead


def video2rgb(video_path, landmark_path, return_fps=False):
    landmark = pd.read_csv(landmark_path)
    _landmark_columns_exist(landmark)
    if landmark.empty:
        raise ValueError("Landmark file is empty.")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or not np.isfinite(fps):
        fps = 30.0

    rgb_values = []
    last_geometry = None

    try:
        for frame_num, row in landmark.iterrows():
            ret, frame = cap.read()
            if not ret:
                break

            if bool(row[" success"]):
                lm_x, lm_y = _extract_landmarks(row)
                min_y = float(np.min(lm_y))
                max_y = float(np.max(lm_y))
                y_range_ext = (max_y - min_y) * 0.2
                last_geometry = (lm_x, lm_y, y_range_ext)

            if last_geometry is None:
                continue

            lm_x, lm_y, y_range_ext = last_geometry
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            lower_face, forehead = _build_roi_points(lm_x, lm_y, y_range_ext)

            means = [_mean_rgb(frame, lower_face), _mean_rgb(frame, forehead)]
            means = [value for value in means if value is not None]
            if not means:
                continue

            rgb_values.append(np.mean(means, axis=0))
    finally:
        cap.release()

    if not rgb_values:
        raise ValueError("No usable face ROI was found in the video.")

    rgb_signal = np.asarray(rgb_values, dtype=float)
    if rgb_signal.shape[0] < max(8, int(round(fps * 2))):
        raise ValueError(
            f"Usable ROI signal is too short: {rgb_signal.shape[0]} frames at {fps:.2f} FPS."
        )
    if not np.isfinite(rgb_signal).all():
        raise ValueError("Extracted RGB signal contains invalid values.")

    if return_fps:
        return rgb_signal, float(fps)
    return rgb_signal
