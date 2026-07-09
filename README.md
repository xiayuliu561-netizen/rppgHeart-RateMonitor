# rPPG Heart Rate Monitor / rPPG 心率监测系统

## English

This project is a Flask-based rPPG (remote photoplethysmography) demo for estimating physiological signals from face videos. It uploads or records a video, extracts facial landmarks with OpenFace, computes an rPPG signal with the POS algorithm, and displays waveform, spectrum, heart-rate, respiration-rate, and simple HRV visualizations.

> This project is for research and demonstration only. It is not a medical device and should not be used for clinical diagnosis or treatment decisions.

### Features

- Video upload analysis for `.avi`, `.mp4`, and `.mov` files.
- Browser camera recording helper, saved through a separate Flask service.
- OpenFace-based facial landmark extraction.
- ROI RGB signal extraction from facial regions.
- POS rPPG signal estimation, band-pass filtering, and FFT-based heart-rate estimation.
- Flask UI with video playback and generated analysis charts.

### Project Structure

```text
.
├── app.py                 # Main Flask app: upload, analysis, and chart rendering
├── cam.py                 # Camera recording Flask app
├── video2rgb.py           # Facial ROI RGB signal extraction
├── rppg_alg.py            # POS rPPG algorithm
├── utils_sig.py           # Filtering, FFT, normalization, dynamic HR helpers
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

### Notes

- The default analysis frame rate is currently set to 30 FPS in `app.py`.
- Generated uploads, converted videos, OpenFace landmark CSV files, and plot outputs are ignored by Git.
- Current UI/code comments may contain mojibake text from an earlier encoding issue; this README is encoded as UTF-8.

## 中文

这是一个基于 Flask 的 rPPG（远程光电容积描记）心率监测演示项目。项目支持上传或录制人脸视频，通过 OpenFace 提取面部关键点，使用 POS 算法估计 rPPG 信号，并展示波形图、频谱图、心率、呼吸率和简化 HRV 可视化结果。

> 本项目仅用于科研与演示，不是医疗器械，不能用于临床诊断、治疗或医疗决策。

### 功能

- 支持上传 `.avi`、`.mp4`、`.mov` 视频进行分析。
- 提供浏览器摄像头录制辅助服务。
- 使用 OpenFace 提取面部关键点。
- 从面部 ROI 区域提取 RGB 时间序列。
- 使用 POS 算法估计 rPPG 信号，并通过带通滤波和 FFT 估算心率。
- Flask 页面支持视频播放和分析图表展示。

### 项目结构

```text
.
├── app.py                 # 主 Flask 应用：上传、分析、图表渲染
├── cam.py                 # 摄像头录制 Flask 应用
├── video2rgb.py           # 面部 ROI RGB 信号提取
├── rppg_alg.py            # POS rPPG 算法
├── utils_sig.py           # 滤波、FFT、归一化、动态心率辅助函数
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

### 说明

- 当前 `app.py` 中默认视频帧率按 30 FPS 处理。
- 上传视频、转换后视频、OpenFace landmark CSV、绘图输出等运行时文件已通过 `.gitignore` 排除。
- 现有页面和代码注释中存在早期编码问题导致的中文乱码；本 README 使用 UTF-8 编码。
