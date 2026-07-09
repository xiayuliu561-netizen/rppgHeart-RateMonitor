# rPPG Heart Rate Monitor / rPPG 心率监测系统

## English

This project is a Flask-based rPPG (remote photoplethysmography) demo for estimating physiological signals from face videos. It uploads or records a face video, extracts facial landmarks with OpenFace, computes an rPPG signal with the POS algorithm, and displays waveform, spectrum, heart-rate, respiration-rate, and optional HRV visualizations.

> This project is for research and demonstration only. It is not a medical device and must not be used for clinical diagnosis, treatment, or safety-critical decisions.

### Current Improvements

- Uses the actual video FPS reported by OpenCV instead of assuming 30 FPS.
- Uses separate FFT bands for heart rate (`0.6-4.0 Hz`) and respiration (`0.1-0.5 Hz`).
- Removes random heart-rate, respiration-rate, and HRV values from the analysis path.
- Computes min/max heart rate from a sliding-window heart-rate trace when enough signal is available.
- Generates HRV spectrum from detected pulse intervals when the signal supports it; otherwise the UI reports that HRV is unavailable.
- Adds validation for empty, constant, NaN, short, and no-face signals.
- Uses secure upload filenames, UUID runtime names, and a 250 MB upload limit.
- Adds lightweight tests for FFT estimation, POS edge cases, video ROI extraction, and Flask routes.

### Features

- Video upload analysis for `.avi`, `.mp4`, and `.mov` files.
- Browser camera recording helper, saved through a separate Flask service.
- OpenFace-based facial landmark extraction.
- ROI RGB signal extraction from facial regions.
- POS rPPG signal estimation, band-pass filtering, and FFT-based rate estimation.
- Flask UI with video playback and generated analysis charts.

### Project Structure

```text
.
├── app.py                 # Main Flask app: upload, analysis, and chart rendering
├── cam.py                 # Camera recording Flask app
├── video2rgb.py           # Facial ROI RGB signal extraction
├── rppg_alg.py            # POS rPPG algorithm
├── utils_sig.py           # Filtering, FFT, normalization, dynamic HR helpers
├── tests/                 # Lightweight automated tests
├── templates/             # Web pages
├── static/                # Static assets
├── openface/              # Local OpenFace runtime, not committed
├── uploads/               # Runtime upload directory, ignored by Git
├── videos/                # Runtime camera output directory, ignored by Git
├── landmarks/             # Runtime OpenFace output directory, ignored by Git
└── results/               # Optional analysis/benchmark outputs
```

### Requirements

- Windows is recommended because the current code expects `openface/FeatureExtraction.exe`.
- Python 3.10+.
- FFmpeg available on `PATH`.
- OpenFace runtime files placed in `openface/`, including `FeatureExtraction.exe` and model files.

Install Python dependencies:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### OpenFace Setup

OpenFace binaries and model files are not committed because the runtime package is large and contains third-party binaries/models. Download OpenFace separately, then place the extracted files under:

```text
openface/
```

The application expects this executable to exist:

```text
openface/FeatureExtraction.exe
```

### Run

Start the main analysis app:

```bash
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

Optional: start the camera recording helper in another terminal:

```bash
python cam.py
```

Open:

```text
http://127.0.0.1:5001
```

Enable Flask debug mode only for local development:

```bash
set FLASK_DEBUG=1
python app.py
```

### Test

```bash
python -m pytest tests -q
python -m compileall app.py cam.py video2rgb.py utils_sig.py rppg_alg.py tests
```

### Notes

- HRV requires enough reliable pulse peaks. For short or noisy clips, the HRV chart may be unavailable.
- Uploaded videos, converted videos, OpenFace landmark CSV files, and plot outputs are ignored by Git.
- OpenFace and FFmpeg are external runtime dependencies and are not installed by `requirements.txt`.

## 中文

这是一个基于 Flask 的 rPPG（远程光电容积描记）心率监测演示项目。项目支持上传或录制人脸视频，通过 OpenFace 提取面部关键点，使用 POS 算法估计 rPPG 信号，并展示波形图、频谱图、心率、呼吸率和可选 HRV 可视化结果。

> 本项目仅用于科研与演示，不是医疗器械，不能用于临床诊断、治疗或任何安全关键决策。

### 当前改进

- 使用 OpenCV 读取到的真实视频 FPS，不再固定假设 30 FPS。
- 心率使用 `0.6-4.0 Hz` 频段，呼吸率使用 `0.1-0.5 Hz` 频段。
- 移除了分析流程中的随机心率、随机呼吸率和随机 HRV 数据。
- 在信号长度足够时，通过滑动窗口心率曲线计算最大/最小心率。
- HRV 频谱来自检测到的脉搏峰间隔；如果信号不支持，则页面显示 HRV 不可用。
- 增加了空信号、常量信号、NaN、过短信号、无人脸 ROI 等边界检查。
- 上传文件使用安全文件名和 UUID 运行时文件名，并限制上传大小为 250 MB。
- 增加了 FFT 估计、POS 边界、视频 ROI 提取和 Flask 路由的轻量测试。

### 功能

- 支持上传 `.avi`、`.mp4`、`.mov` 视频进行分析。
- 提供浏览器摄像头录制辅助服务。
- 使用 OpenFace 提取面部关键点。
- 从面部 ROI 区域提取 RGB 时间序列。
- 使用 POS 算法估计 rPPG 信号，并通过带通滤波和 FFT 估算心率/呼吸率。
- Flask 页面支持视频播放和分析图表展示。

### 项目结构

```text
.
├── app.py                 # 主 Flask 应用：上传、分析、图表渲染
├── cam.py                 # 摄像头录制 Flask 应用
├── video2rgb.py           # 面部 ROI RGB 信号提取
├── rppg_alg.py            # POS rPPG 算法
├── utils_sig.py           # 滤波、FFT、归一化、动态心率辅助函数
├── tests/                 # 轻量自动化测试
├── templates/             # 页面模板
├── static/                # 静态资源
├── openface/              # 本地 OpenFace 运行包，不提交到 Git
├── uploads/               # 运行时上传目录，Git 忽略
├── videos/                # 摄像头录制输出目录，Git 忽略
├── landmarks/             # OpenFace 输出目录，Git 忽略
└── results/               # 可选分析/基准测试输出
```

### 环境要求

- 推荐使用 Windows，因为当前代码默认调用 `openface/FeatureExtraction.exe`。
- Python 3.10 或更高版本。
- 系统已安装 FFmpeg，并加入 `PATH`。
- 已单独准备 OpenFace 运行文件，并放入 `openface/` 目录。

安装 Python 依赖：

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
pip install -r requirements-dev.txt
```

### OpenFace 配置

OpenFace 二进制文件和模型文件体积较大，并且属于第三方运行依赖，因此没有提交到仓库。请单独下载 OpenFace，并将解压后的文件放到：

```text
openface/
```

程序默认需要找到以下文件：

```text
openface/FeatureExtraction.exe
```

### 运行方法

启动主分析应用：

```bash
python app.py
```

浏览器打开：

```text
http://127.0.0.1:5000
```

可选：在另一个终端启动摄像头录制辅助服务：

```bash
python cam.py
```

浏览器打开：

```text
http://127.0.0.1:5001
```

仅本地开发时启用 Flask debug：

```bash
set FLASK_DEBUG=1
python app.py
```

### 测试

```bash
python -m pytest tests -q
python -m compileall app.py cam.py video2rgb.py utils_sig.py rppg_alg.py tests
```

### 说明

- HRV 需要足够稳定的脉搏峰。视频过短或信号噪声较大时，HRV 图可能不可用。
- 上传视频、转换后视频、OpenFace landmark CSV、绘图输出等运行时文件已通过 `.gitignore` 排除。
- OpenFace 和 FFmpeg 是外部运行依赖，不会由 `requirements.txt` 自动安装。
