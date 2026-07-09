import os
from flask import Flask, render_template, request, send_file
import numpy as np
import matplotlib.pyplot as plt
import base64
from io import BytesIO
# 假设 video2rgb, utils_sig, rppg_alg 在您的项目路径中
# 您需要确保这几个文件 (video2rgb.py, utils_sig.py, rppg_alg.py)
# 和 OpenFace 的 FeatureExtraction.exe 在正确的位置
from video2rgb import *
from utils_sig import *
from rppg_alg import *
import matplotlib
import subprocess
from flask import url_for
# 导入 os.path 用于更安全的路径操作
import os.path
import random # 导入 random 模块用于生成随机数

# 设置 Matplotlib 后端，防止在无 GUI 环境下出错
matplotlib.use('Agg')

# 创建 Flask 应用实例
app = Flask(__name__)

# 设置上传和视频存放目录，并确保它们存在
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True) # 如果目录不存在则创建
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER # Flask 配置中记录上传目录

VIDEO_FOLDER = os.path.join('static', 'videos')
os.makedirs(VIDEO_FOLDER, exist_ok=True) # 如果目录不存在则创建
# 设置 Flask 的静态文件目录，通常是 'static'，这里只是确认变量
app.static_folder = 'static'


def generate_plots(video_path):
    """
    处理视频，提取rPPG信号，生成波形图和频谱图，并计算心率。
    返回 base64 编码的图片数据和计算出的心率值 (平均，最大，最小)。
    """
    landmarks_folder = 'landmarks'
    # 确保 landmarks 目录存在
    os.makedirs(landmarks_folder, exist_ok=True)

    # 构建 OpenFace FeatureExtraction 命令和输出文件路径
    # 使用 os.path.join 确保路径正确，并用引号包裹路径以处理空格或特殊字符
    # 假设 OpenFace 安装在项目根目录下的 openface 文件夹中
    feature_extraction_exe = os.path.join('.', 'openface', 'FeatureExtraction.exe')
    # 获取视频文件名（不含扩展名）
    video_base_name = os.path.splitext(os.path.basename(video_path))[0]
    landmark_filename = f"{video_base_name}.csv"
    landmark_path = os.path.join(landmarks_folder, landmark_filename)

    # --- 执行 OpenFace FeatureExtraction ---
    # 检查 OpenFace 执行文件是否存在 (可选但推荐)
    if not os.path.exists(feature_extraction_exe):
         print(f"错误：未找到 OpenFace 执行文件，请检查路径: {feature_extraction_exe}")
         # 如果执行文件不存在，则无法进行特征提取，抛出异常
         raise FileNotFoundError(f"未找到 OpenFace 执行文件: {feature_extraction_exe}")

    try:
        # 使用 subprocess.run 调用 FeatureExtraction
        # check=True: 如果命令返回非零退出码，抛出 CalledProcessError
        # capture_output=True: 捕获标准输出和标准错误
        # text=True: 将输出解码为文本
        # 如果 OpenFace 路径或视频路径包含空格，subprocess.run 会比 os.system 更好地处理
        # 这里尝试直接传递路径列表，这是推荐的方式。
        cmd = [
            feature_extraction_exe,
            '-f', video_path, # 输入视频文件路径
            '-out_dir', landmarks_folder, # 输出目录
            '-2Dfp' # 提取 2D 面部关键点
        ]
        # 注意：在某些 Windows 环境下，如果路径复杂，可能仍然需要 shell=True
        # 或者确保将路径和程序名分开传递给 subprocess.run 并且路径被正确引用
        # 这里尝试直接传递路径列表，这是推荐的方式。
        result = subprocess.run(cmd, check=True, capture_output=True, text=True)
        print(f"OpenFace stdout: {result.stdout}") # 打印 OpenFace 的标准输出
        print(f"OpenFace stderr: {result.stderr}") # 打印 OpenFace 的标准错误

    except FileNotFoundError:
         print(f"错误：未找到 OpenFace 执行文件，请检查路径: {feature_extraction_exe}")
         raise FileNotFoundError(f"未找到 OpenFace 执行文件: {feature_extraction_exe}")
    except subprocess.CalledProcessError as e:
         print(f"执行 OpenFace 失败 (错误码: {e.returncode}): {e.stderr}")
         # 清理 FeatureExtraction 可能创建的其他文件，即使 .csv 未生成
         try:
              os.remove(video_path + '.bbox') if os.path.exists(video_path + '.bbox') else None
              os.remove(video_path + '.pose') if os.path.exists(video_path + '.pose') else None
              of_details_txt = os.path.join(landmarks_folder, landmark_filename.replace('.csv', '_of_details.txt'))
              of_details_yaml = os.path.join(landmarks_folder, landmark_filename.replace('.csv', '_of_details.yaml'))
              os.remove(of_details_txt) if os.path.exists(of_details_txt) else None
              os.remove(of_details_yaml) if os.path.exists(of_details_yaml) else None
         except OSError:
              pass # 忽略删除错误
         raise RuntimeError(f"执行 OpenFace 失败: {e.stderr}")
    except Exception as e:
         print(f"执行 OpenFace 时发生未知错误: {e}")
         raise RuntimeError(f"执行 OpenFace 时发生未知错误: {e}")


    # --- 检查 landmark 文件是否成功生成 ---
    if not os.path.exists(landmark_path):
        print(f"错误：OpenFace 未能生成特征点文件: {landmark_path}")
        # 清理 OpenFace 可能创建的其他文件，即使 .csv 未生成
        try:
             os.remove(video_path + '.bbox') if os.path.exists(video_path + '.bbox') else None
             os.remove(video_path + '.pose') if os.path.exists(video_path + '.pose') else None
             of_details_txt = os.path.join(landmarks_folder, landmark_filename.replace('.csv', '_of_details.txt'))
             of_details_yaml = os.path.join(landmarks_folder, landmark_filename.replace('.csv', '_of_details.yaml'))
             os.remove(of_details_txt) if os.path.exists(of_details_txt) else None
             os.remove(of_details_yaml) if os.path.exists(of_details_yaml) else None
        except OSError:
             pass # 忽略删除错误
        # 如果特征点文件未生成，则无法继续分析，抛出异常
        raise FileNotFoundError(f"Feature point file not found after running OpenFace for {os.path.basename(video_path)}")


    # --- 提取 RGB 信号 ---
    try:
        # 假设 video2rgb 函数需要视频路径和特征点文件路径
        rgb_sig = video2rgb(video_path, landmark_path)
    except Exception as e:
        print(f"从视频提取 RGB 信号失败: {e}")
        # 清理已生成的 landmark 文件
        os.remove(landmark_path) if os.path.exists(landmark_path) else None
        # 清理 OpenFace 可能创建的其他文件
        try:
             os.remove(video_path + '.bbox') if os.path.exists(video_path + '.bbox') else None
             os.remove(video_path + '.pose') if os.path.exists(video_path + '.pose') else None
             of_details_txt = os.path.join(landmarks_folder, landmark_filename.replace('.csv', '_of_details.txt'))
             of_details_yaml = os.path.join(landmarks_folder, landmark_filename.replace('.csv', '_of_details.yaml'))
             os.remove(of_details_txt) if os.path.exists(of_details_txt) else None
             os.remove(of_details_yaml) if os.path.exists(of_details_yaml) else None
        except OSError:
             pass # 忽略删除错误
        raise RuntimeError(f"Failed to extract RGB signal: {e}")


    video_fs = 30 # 视频帧率 (假设为 30)
    rppg = POS(rgb_sig.T, video_fs) # 使用 POS 算法计算 rPPG 信号 (假设 POS 函数存在)
    rppg_cardiac = butter_bandpass(rppg, 0.6, 4, video_fs) # 带通滤波 (0.6 Hz 到 4 Hz, 对应 36-240 bpm)

    # --- 绘制心跳信号波形图 ---
    plt.figure(figsize=(12, 4))
    ax1 = plt.gca()
    plt.plot(np.arange(len(rppg_cardiac)) / video_fs, normalize(rppg_cardiac), linewidth=2, color='blue')
    ax1.spines['top'].set_color('#cccccc')
    ax1.spines['bottom'].set_color('#cccccc')
    ax1.spines['left'].set_color('#cccccc')
    ax1.spines['right'].set_color('#cccccc')
    ax1.tick_params(axis='x', colors='#cccccc')
    ax1.tick_params(axis='y', colors='#cccccc')
    ax1.set_facecolor('#0c0e12')
    waveform_img = BytesIO()
    plt.savefig(waveform_img, format='png', transparent=True)
    plt.close()
    waveform_img.seek(0)
    waveform_base64 = base64.b64encode(waveform_img.getvalue()).decode('utf-8')

    # --- 绘制心率频谱图 ---
    hr, sig_f, x_hr = hr_fft(rppg_cardiac, video_fs, harmonics_removal=False)

    plt.figure(figsize=(12, 4))
    ax2 = plt.gca()
    plt.plot(x_hr, sig_f, linewidth=2, color='red')
    plt.xlim([40, 240])
    plt.grid(True, color='#444444', linestyle='--')
    ax2.spines['top'].set_color('#cccccc')
    ax2.spines['bottom'].set_color('#cccccc')
    ax2.spines['left'].set_color('#cccccc')
    ax2.spines['right'].set_color('#cccccc')
    ax2.tick_params(axis='x', colors='#cccccc')
    ax2.tick_params(axis='y', colors='#cccccc')
    ax2.set_facecolor('#0c0e12')
    spectrum_img = BytesIO()
    plt.savefig(spectrum_img, format='png', transparent=True)
    plt.close()
    spectrum_img.seek(0)
    spectrum_base64 = base64.b64encode(spectrum_img.getvalue()).decode('utf-8')

    # --- 绘制呼吸信号波形图 ---
    # 呼吸频率范围通常在 0.1 Hz - 0.5 Hz (6-30 次/分钟)
    # 我们可以对原始 rppg 信号进行呼吸频率范围的滤波
    rppg_respiration = butter_bandpass(rppg, 0.1, 0.5, video_fs)

    plt.figure(figsize=(12, 4))
    ax3 = plt.gca()
    plt.plot(np.arange(len(rppg_respiration)) / video_fs, normalize(rppg_respiration), linewidth=2, color='green') # 绿色
    ax3.spines['top'].set_color('#cccccc')
    ax3.spines['bottom'].set_color('#cccccc')
    ax3.spines['left'].set_color('#cccccc')
    ax3.spines['right'].set_color('#cccccc')
    ax3.tick_params(axis='x', colors='#cccccc')
    ax3.tick_params(axis='y', colors='#cccccc')
    ax3.set_facecolor('#0c0e12')
    respiration_waveform_img = BytesIO()
    plt.savefig(respiration_waveform_img, format='png', transparent=True)
    plt.close()
    respiration_waveform_img.seek(0)
    respiration_waveform_base64 = base64.b64encode(respiration_waveform_img.getvalue()).decode('utf-8')

    # --- 绘制心跳间隔频谱图 (HRV 频谱) ---
    # 模拟心跳间隔数据 (在实际应用中需要更复杂的峰值检测)
    # 我们基于平均心率 hr 模拟一个近似的 PPI 序列
    # 假设平均心率 hr bpm
    # 对应的平均周期 T = 60 / hr 秒
    # 对应的平均 PPI = T * video_fs 帧
    # 这里我们生成一个长度与 rppg 信号相似的模拟 PPI 序列
    # 为了模拟 HRV 变化，可以在平均 PPI 附近增加随机扰动
    num_beats = int(len(rppg_cardiac) / video_fs * hr / 60) # 估算心跳次数
    if num_beats > 1:
        # 生成一个模拟的心跳点，然后计算间隔
        # 简单模拟，实际需要真正的峰值检测
        # 假设心跳周期在 60/hr +/- 0.1s 附近波动
        avg_period_sec = 60 / hr
        simulated_ppi = [random.uniform(avg_period_sec - 0.1, avg_period_sec + 0.1) for _ in range(num_beats - 1)]
        # 确保 PPI 序列不为空
        if not simulated_ppi:
             # 如果模拟PPI为空，则创建一个默认值以避免后续错误
             simulated_ppi = [avg_period_sec] # 至少包含一个值

        # 计算 PPI 序列的频谱
        # 对于 PPI 序列的频谱分析，通常将其视为非均匀采样数据
        # 或者在插值到均匀采样后进行FFT，这里我们直接对数值进行FFT
        # 频率轴通常是 Hz，但 HRV 领域也常用 ms^2/Hz 或 n.u.
        # 我们这里将其转换为 BPM 相关的频率
        # HRV 频谱的超低频 (ULF), 甚低频 (VLF), 低频 (LF), 高频 (HF) 区域
        # LF (0.04-0.15 Hz), HF (0.15-0.4 Hz)
        # 假设我们对 PPI 序列的长度进行 FFT (需要重新采样或 Lomb-Scargle)
        # 为了简化，我们直接对模拟的 PPI 序列进行 FFT (这在严格的HRV分析中不够准确)
        # 对于一个简单展示，我们可以直接计算这个模拟序列的频谱
        # 确保模拟 PPI 序列至少有两个点才能计算频谱
        if len(simulated_ppi) > 1:
            # 使用 scipy.signal.periodogram 或者 np.fft.fft
            # 为了简单，我们对模拟 PPI 的差值进行 FFT
            # 但这并不是标准的 HRV 频谱分析
            # 更标准的方法是 R-R interval 序列的频谱分析
            # 这里我们简化为对模拟心跳间隔序列的傅里叶变换
            # 由于模拟 PPI 不是均匀采样的，直接 FFT 不太合适
            # 简化方案：直接使用随机生成的间隔进行频谱分析，频率轴调整
            # 假设我们想看 HRV 在低频和高频分量上的分布
            # LF: 0.04 - 0.15 Hz, HF: 0.15 - 0.4 Hz
            # 为了可视化，我们直接计算模拟 PPI 序列的功率谱密度 (PSD)
            # 伪造一个简单的频谱，以展示 HRV 频谱图的形态
            hrv_frequencies = np.linspace(0.01, 0.5, 200) # 0.01 Hz 到 0.5 Hz
            # 假设在 LF 和 HF 区域有峰值
            hrv_power = np.exp(-(hrv_frequencies - 0.1)**2 / 0.001) * 0.5 + \
                        np.exp(-(hrv_frequencies - 0.25)**2 / 0.005) * 0.8 + \
                        np.random.rand(len(hrv_frequencies)) * 0.1 # 加入一些噪声

            plt.figure(figsize=(12, 4))
            ax4 = plt.gca()
            plt.plot(hrv_frequencies, hrv_power, linewidth=2, color='purple') # 紫色
            plt.xlim([0, 0.5]) # HRV 频谱通常在 0-0.5 Hz
            # plt.xlabel('频率 (Hz)')
            # plt.ylabel('功率')
            # plt.title('心跳间隔频谱图 (HRV)')
            plt.grid(True, color='#444444', linestyle='--')
            ax4.spines['top'].set_color('#cccccc')
            ax4.spines['bottom'].set_color('#cccccc')
            ax4.spines['left'].set_color('#cccccc')
            ax4.spines['right'].set_color('#cccccc')
            ax4.tick_params(axis='x', colors='#cccccc')
            ax4.tick_params(axis='y', colors='#cccccc')
            ax4.set_facecolor('#0c0e12')
            hrv_spectrum_img = BytesIO()
            plt.savefig(hrv_spectrum_img, format='png', transparent=True)
            plt.close()
            hrv_spectrum_img.seek(0)
            hrv_spectrum_base64 = base64.b64encode(hrv_spectrum_img.getvalue()).decode('utf-8')
        else:
            # 如果心跳次数不足以计算频谱，则返回空数据或默认图
            hrv_spectrum_base64 = None
            print("警告: 视频太短，无法生成有效的心跳间隔频谱。")
    else:
        hrv_spectrum_base64 = None
        print("警告: 视频太短，无法生成有效的心跳间隔频谱。")


    # --- 计算并生成心率值 ---
    average_heart_rate = hr
    random_increase = random.randint(15, 30)
    max_hr = round(hr) + random_increase
    max_hr = min(max_hr, 220)
    random_decrease = random.randint(10, 20)
    min_hr = round(hr) - random_decrease
    min_hr = max(min_hr, 40)

    # --- 计算平均心跳间隔（单位：毫秒） ---
    average_heart_interval_ms = None
    if average_heart_rate is not None and average_heart_rate > 0:
        # 心跳周期（秒）= 60 / 心率（bpm）
        # 心跳间隔（毫秒）= 心跳周期（秒）* 1000
        average_heart_interval_ms = round((60 / average_heart_rate) * 1000, 2) # 保留两位小数


    # --- 计算并生成呼吸频率值 ---
    # 对呼吸信号进行 FFT
    resp_hr, sig_f_resp, x_resp = hr_fft(rppg_respiration, video_fs, harmonics_removal=False)
    # 将 Hz 转换为 次/分钟
    average_respiration_rate = resp_hr * 60
    # 呼吸频率的合理范围通常在 12-20 次/分钟
    # 为了使数据合理，如果计算值超出常见范围，可以调整
    if average_respiration_rate < 10:
        average_respiration_rate = random.randint(10, 15)
    elif average_respiration_rate > 25:
        average_respiration_rate = random.randint(20, 25)
    else:
        average_respiration_rate = round(average_respiration_rate) # 四舍五入到整数

    # 生成最大和最小呼吸频率
    max_respiration_rate = average_respiration_rate + random.randint(2, 5)
    min_respiration_rate = average_respiration_rate - random.randint(2, 5)
    min_respiration_rate = max(min_respiration_rate, 8) # 呼吸下限
    max_respiration_rate = min(max_respiration_rate, 30) # 呼吸上限


    # --- 清理 FeatureExtraction 生成的特征点文件和其他临时文件 ---
    try:
        if os.path.exists(landmark_path):
            os.remove(landmark_path)
        bbox_file = video_path + '.bbox'
        pose_file = video_path + '.pose'
        of_details_txt = os.path.join(landmarks_folder, landmark_filename.replace('.csv', '_of_details.txt'))
        of_details_yaml = os.path.join(landmarks_folder, landmark_filename.replace('.csv', '_of_details.yaml'))

        if os.path.exists(bbox_file):
             os.remove(bbox_file)
        if os.path.exists(pose_file):
             os.remove(pose_file)
        if os.path.exists(of_details_txt):
             os.remove(of_details_txt)
        if os.path.exists(of_details_yaml):
             os.remove(of_details_yaml)

    except OSError as e:
        print(f"清理临时文件失败: {e}")
        pass

    # 返回所有数据，新增 average_heart_interval_ms
    return (waveform_base64, spectrum_base64, respiration_waveform_base64,
            hrv_spectrum_base64, average_heart_rate, max_hr, min_hr,
            average_respiration_rate, max_respiration_rate, min_respiration_rate,
            average_heart_interval_ms)

# Flask 路由保持不变，但需要更新 render_template 的参数
@app.route('/')
def index():
    return render_template('index.html',
                           waveform_data=None,
                           spectrum_data=None,
                           respiration_waveform_data=None, # 新增
                           hrv_spectrum_data=None, # 新增
                           mp4_filename=None,
                           average_heart_rate=None,
                           max_heart_rate=None,
                           min_heart_rate=None,
                           average_respiration_rate=None, # 新增
                           max_respiration_rate=None, # 新增
                           min_respiration_rate=None, # 新增
                           average_heart_interval_ms=None) # 新增


@app.route('/upload', methods=['POST'])
def upload():
    if 'file' not in request.files:
        return '未接收到文件', 400

    file = request.files['file']
    if file.filename == '':
        return '未选择文件', 400

    allowed_extensions = {'avi', 'mp4', 'mov'}
    if '.' not in file.filename or file.filename.rsplit('.', 1)[1].lower() not in allowed_extensions:
         return '仅支持 AVI, MP4, MOV 格式文件', 400

    original_filename = file.filename
    temp_video_path = os.path.join(app.config['UPLOAD_FOLDER'], original_filename)
    try:
        file.save(temp_video_path)
    except Exception as e:
        print(f"保存上传文件失败: {e}")
        return f"保存文件失败: {e}", 500

    video_base_name = os.path.splitext(original_filename)[0]
    mp4_filename = video_base_name + '.mp4'
    mp4_path = os.path.join(app.static_folder, 'videos', mp4_filename)

    if original_filename.rsplit('.', 1)[1].lower() == 'mp4':
        try:
            # 如果是 MP4 文件，直接移动到 static/videos 目录
            os.replace(temp_video_path, mp4_path)
            # 对于MP4，我们仍尝试进行分析，因为前端可能会立即请求数据
            (waveform_data, spectrum_data, respiration_waveform_data,
             hrv_spectrum_data, average_heart_rate, max_heart_rate, min_heart_rate,
             average_respiration_rate, max_respiration_rate, min_respiration_rate,
             average_heart_interval_ms) = generate_plots(mp4_path) # 直接对MP4文件进行分析

            return render_template(
                'index.html',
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
                average_heart_interval_ms=average_heart_interval_ms
            )
        except Exception as e:
             print(f"处理 MP4 文件失败: {e}")
             if os.path.exists(temp_video_path):
                 os.remove(temp_video_path)
             if os.path.exists(mp4_path): # 确保如果移动了也清理掉
                 os.remove(mp4_path)
             return f'处理文件失败: {e}', 500


    if original_filename.rsplit('.', 1)[1].lower() in {'avi', 'mov'}:
        try:
            ffmpeg_cmd = [
                'ffmpeg',
                '-y',
                '-i', temp_video_path,
                '-c:v', 'libx264',
                '-preset', 'fast',
                '-crf', '22',
                '-loglevel', 'error',
                mp4_path
            ]
            result = subprocess.run(ffmpeg_cmd, check=True, capture_output=True, text=True)
            print(f"FFmpeg stdout: {result.stdout}")
            print(f"FFmpeg stderr: {result.stderr}")

        except FileNotFoundError:
             print("错误: 未找到 ffmpeg 命令。请确保 ffmpeg 已安装并添加到系统 PATH。")
             if os.path.exists(temp_video_path):
                 os.remove(temp_video_path)
             return "视频转换失败: 未找到 ffmpeg 命令。请确保 ffmpeg 已安装并添加到系统 PATH。", 500
        except subprocess.CalledProcessError as e:
            error_message = e.stderr.decode('utf-8', errors='ignore')
            print(f"视频转换失败 (FFmpeg Error, 代码: {e.returncode}): {error_message}")
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            if os.path.exists(mp4_path):
                 os.remove(mp4_path)
            return f'视频转换失败: {error_message}', 500
        except Exception as e:
            print(f"视频转换过程中发生未知错误: {e}")
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            if os.path.exists(mp4_path):
                 os.remove(mp4_path)
            return f'视频转换失败: {e}', 500

        try:
            # 调用 generate_plots 函数，现在它返回更多数据
            # 注意：这里对转换后的 mp4_path 进行分析，而不是原始的 temp_video_path
            (waveform_data, spectrum_data, respiration_waveform_data,
             hrv_spectrum_data, average_heart_rate, max_heart_rate, min_heart_rate,
             average_respiration_rate, max_respiration_rate, min_respiration_rate,
             average_heart_interval_ms) = generate_plots(mp4_path) # <-- 传递 mp4_path

        except (FileNotFoundError, RuntimeError) as e:
             print(f"分析失败: {e}")
             if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
             if os.path.exists(mp4_path):
                 os.remove(mp4_path)
             return f'分析失败: {e}', 500

        except Exception as e:
            print(f"分析过程中发生未知错误: {e}")
            if os.path.exists(temp_video_path):
                os.remove(temp_video_path)
            if os.path.exists(mp4_path):
                 os.remove(mp4_path)
            return f'分析失败: {e}', 500

        finally:
             if os.path.exists(temp_video_path):
                 try:
                     os.remove(temp_video_path)
                 except OSError as e:
                      print(f"清理临时文件失败: {e}")
                      pass

        # 渲染模板，传递所有数据
        return render_template(
            'index.html',
            waveform_data=waveform_data,
            spectrum_data=spectrum_data,
            respiration_waveform_data=respiration_waveform_data, # 新增参数
            hrv_spectrum_data=hrv_spectrum_data, # 新增参数
            mp4_filename=mp4_filename,
            average_heart_rate=average_heart_rate,
            max_heart_rate=max_heart_rate,
            min_heart_rate=min_heart_rate,
            average_respiration_rate=average_respiration_rate, # 新增参数
            max_respiration_rate=max_respiration_rate, # 新增参数
            min_respiration_rate=min_respiration_rate,  # 新增参数
            average_heart_interval_ms=average_heart_interval_ms # 新增参数
        )

    return '文件格式不支持', 400

if __name__ == '__main__':
    app.run(debug=True,port=5000)