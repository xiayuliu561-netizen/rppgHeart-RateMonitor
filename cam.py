import os
import subprocess
from datetime import datetime

from flask import Flask, jsonify, render_template, request


app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = os.path.join(os.path.dirname(__file__), "videos")
app.config["MAX_CONTENT_LENGTH"] = 250 * 1024 * 1024


def convert_to_avi(input_path, output_path):
    command = [
        "ffmpeg",
        "-y",
        "-i",
        input_path,
        "-c:v",
        "mpeg4",
        "-qscale:v",
        "2",
        "-c:a",
        "pcm_s16le",
        output_path,
    ]
    subprocess.run(command, check=True, capture_output=True, text=True)


@app.route("/")
def index():
    return render_template("cam.html")


@app.route("/upload", methods=["POST"])
def handle_upload():
    webm_path = None
    try:
        if "video" not in request.files:
            return jsonify({"success": False, "error": "No video file received."}), 400

        os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        webm_path = os.path.join(app.config["UPLOAD_FOLDER"], f"temp_{timestamp}.webm")
        avi_path = os.path.join(app.config["UPLOAD_FOLDER"], f"recording_{timestamp}.avi")

        video_file = request.files["video"]
        video_file.save(webm_path)

        convert_to_avi(webm_path, avi_path)
        os.remove(webm_path)

        return jsonify(
            {
                "success": True,
                "filename": f"recording_{timestamp}.avi",
                "path": avi_path,
            }
        )

    except FileNotFoundError:
        return jsonify({"success": False, "error": "FFmpeg was not found on PATH."}), 500
    except subprocess.CalledProcessError as e:
        return jsonify(
            {"success": False, "error": f"Video conversion failed: {e.stderr}"}
        ), 500
    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 500
    finally:
        if webm_path and os.path.exists(webm_path):
            try:
                os.remove(webm_path)
            except OSError:
                pass


if __name__ == "__main__":
    debug = os.environ.get("FLASK_DEBUG", "0") == "1"
    app.run(port=5001, debug=debug)
