#!/usr/bin/env python3
"""
Live camera stream for Logitech 720p USB webcam on Raspberry Pi.
Open http://<pi-ip>:5000 in a browser on the same network.

Setup:
    sudo apt update
    sudo apt install -y python3-opencv python3-flask
    python3 stream.py

Find your Pi's IP with:  hostname -I
Check the camera is detected with:  ls /dev/video*   (or: v4l2-ctl --list-devices)
"""

import time
import threading
import cv2
from flask import Flask, Response, render_template_string

CAMERA_INDEX = 0      # change to 1 if /dev/video0 isn't the webcam
WIDTH = 1280          # 720p
HEIGHT = 720
FPS = 30
JPEG_QUALITY = 80     # lower (e.g. 60) if the stream lags over Wi-Fi

app = Flask(__name__)

PAGE = """
<!doctype html>
<html>
<head>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>Pi Live Camera</title>
  <style>
    body { margin:0; background:#111; color:#eee; font-family:sans-serif; text-align:center; }
    img  { max-width:100%; height:auto; margin-top:10px; border-radius:8px; }
  </style>
</head>
<body>
  <h2>Raspberry Pi Live Camera</h2>
  <img src="{{ url_for('video_feed') }}">
</body>
</html>
"""


class Camera:
    """Reads frames in a background thread so the latest frame is always ready."""

    def __init__(self):
        # CAP_V4L2 is the right backend for USB webcams on Linux
        self.cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_V4L2)
        # MJPG makes the Logitech deliver 720p at 30 fps over USB
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, WIDTH)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, HEIGHT)
        self.cap.set(cv2.CAP_PROP_FPS, FPS)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        if not self.cap.isOpened():
            raise RuntimeError("Could not open camera. Check CAMERA_INDEX and USB connection.")

        self.frame = None
        self.lock = threading.Lock()
        self.running = True
        threading.Thread(target=self._reader, daemon=True).start()

    def _reader(self):
        while self.running:
            ok, frame = self.cap.read()
            if ok:
                with self.lock:
                    self.frame = frame
            else:
                time.sleep(0.05)

    def get_jpeg(self):
        with self.lock:
            frame = None if self.frame is None else self.frame.copy()
        if frame is None:
            return None
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        return buf.tobytes() if ok else None


camera = Camera()


def generate():
    while True:
        jpg = camera.get_jpeg()
        if jpg is None:
            time.sleep(0.05)
            continue
        yield (b"--frame\r\n"
               b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n")
        time.sleep(1 / FPS)


@app.route("/")
def index():
    return render_template_string(PAGE)


@app.route("/video_feed")
def video_feed():
    return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")


if __name__ == "__main__":
    # host 0.0.0.0 makes it reachable from other devices on your network
    app.run(host="0.0.0.0", port=5000, threaded=True)
