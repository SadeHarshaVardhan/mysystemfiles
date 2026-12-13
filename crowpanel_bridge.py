"""CrowPanel bridge: lets an ESP32 CrowPanel show the Pi screen and send touches.

Routes (added to the Aura Flask app):
  /screen.jpg                 the Pi screen as an 800x480 JPEG
  /touch?x=400&y=240          click at that CrowPanel position (800x480)
  /touch?x=400&y=240&b=right  right click
  /crowpanel/status           quick check page (shows which tools were found)

Tools used on the Pi (install once):
  sudo apt install -y grim scrot xdotool ydotool
  Pi OS default desktop (Wayland) -> grim + ydotool.  Older X11 desktop -> scrot + xdotool.
"""

import glob
import os
import shutil
import subprocess
import threading
import time

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, request

crowpanel = Blueprint("crowpanel", __name__)

PANEL_W, PANEL_H = 800, 480
JPEG_QUALITY = int(os.getenv("AURA_CROWPANEL_QUALITY", "45"))
CACHE_SECONDS = 0.15                      # several requests in a moment share one capture

_lock = threading.Lock()
_cache = {"time": 0.0, "jpeg": None}
_screen = {"w": 0, "h": 0}               # real size of the Pi screen, found from the last capture
_grab_method = {"name": None}


def _env():
    env = dict(os.environ)
    env.setdefault("DISPLAY", ":0")
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    if "WAYLAND_DISPLAY" not in env:
        socks = [s for s in sorted(glob.glob(os.path.join(env["XDG_RUNTIME_DIR"], "wayland-*")))
                 if not s.endswith(".lock")]
        env["WAYLAND_DISPLAY"] = os.path.basename(socks[0]) if socks else "wayland-0"
    return env


def _grab_grim():
    if not shutil.which("grim"):
        return None
    out = subprocess.run(["grim", "-t", "jpeg", "-q", "90", "-"], env=_env(), capture_output=True, timeout=5)
    if out.returncode != 0 or not out.stdout:
        return None
    return cv2.imdecode(np.frombuffer(out.stdout, np.uint8), cv2.IMREAD_COLOR)


def _grab_scrot():
    if not shutil.which("scrot"):
        return None
    path = "/dev/shm/aura_crowpanel.jpg"          # RAM, not the SD card
    res = subprocess.run(["scrot", "-o", "-q", "90", path], env=_env(), capture_output=True, timeout=5)
    if res.returncode != 0 or not os.path.exists(path):
        return None
    return cv2.imread(path)


def _grab_screen():
    methods = {"grim": _grab_grim, "scrot": _grab_scrot}
    order = [_grab_method["name"]] if _grab_method["name"] else ["grim", "scrot"]
    for name in order:
        try:
            frame = methods[name]()
        except Exception:
            frame = None
        if frame is not None:
            _grab_method["name"] = name
            return frame
    _grab_method["name"] = None
    return None


def _fit(frame):
    """Scale to 800x480 keeping the shape; black bars if the ratio differs."""
    h, w = frame.shape[:2]
    scale = min(PANEL_W / w, PANEL_H / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    canvas = np.zeros((PANEL_H, PANEL_W, 3), np.uint8)
    x0, y0 = (PANEL_W - nw) // 2, (PANEL_H - nh) // 2
    canvas[y0:y0 + nh, x0:x0 + nw] = cv2.resize(frame, (nw, nh), interpolation=cv2.INTER_AREA)
    return canvas, (x0, y0, nw, nh)


_layout = {"x0": 0, "y0": 0, "nw": PANEL_W, "nh": PANEL_H}


def current_jpeg():
    with _lock:
        if _cache["jpeg"] is not None and time.time() - _cache["time"] < CACHE_SECONDS:
            return _cache["jpeg"]
        frame = _grab_screen()
        if frame is None:
            return None
        _screen["h"], _screen["w"] = frame.shape[:2]
        canvas, (x0, y0, nw, nh) = _fit(frame)
        _layout.update(x0=x0, y0=y0, nw=nw, nh=nh)
        ok, buf = cv2.imencode(".jpg", canvas, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            return None
        _cache.update(time=time.time(), jpeg=buf.tobytes())
        return _cache["jpeg"]


def panel_to_screen(px, py):
    """CrowPanel touch position -> real Pi screen pixel."""
    if not _screen["w"]:
        current_jpeg()
    if not _screen["w"]:
        return None
    fx = (px - _layout["x0"]) / max(1, _layout["nw"])
    fy = (py - _layout["y0"]) / max(1, _layout["nh"])
    if not (0 <= fx <= 1 and 0 <= fy <= 1):
        return None                                  # touched a black bar
    return int(fx * (_screen["w"] - 1)), int(fy * (_screen["h"] - 1))


def _click(x, y, right=False):
    """Move the mouse and click. Returns the tool name used, or None."""
    env = _env()
    wayland = _grab_method["name"] == "grim"
    if wayland and shutil.which("ydotool"):
        button = "0xC1" if right else "0xC0"        # right / left click (press + release)
        subprocess.run(["ydotool", "mousemove", "-a", "-x", str(x), "-y", str(y)], env=env, timeout=3)
        subprocess.run(["ydotool", "click", button], env=env, timeout=3)
        return "ydotool"
    if shutil.which("xdotool"):
        subprocess.run(["xdotool", "mousemove", str(x), str(y), "click", "3" if right else "1"],
                       env=env, timeout=3)
        return "xdotool"
    return None


@crowpanel.route("/screen.jpg")
def screen_jpg():
    data = current_jpeg()
    if data is None:
        return Response("screen capture failed - install grim (Wayland) or scrot (X11)", status=503)
    return Response(data, mimetype="image/jpeg", headers={"Cache-Control": "no-store"})


@crowpanel.route("/touch")
def touch():
    try:
        px, py = int(request.args["x"]), int(request.args["y"])
    except (KeyError, ValueError):
        return jsonify(ok=False, error="need x and y"), 400
    point = panel_to_screen(px, py)
    if point is None:
        return jsonify(ok=False, error="outside the screen"), 200
    tool = _click(point[0], point[1], right=request.args.get("b") == "right")
    if tool is None:
        return jsonify(ok=False, error="install ydotool (Wayland) or xdotool (X11)"), 500
    return jsonify(ok=True, x=point[0], y=point[1], tool=tool)


@crowpanel.route("/crowpanel/status")
def status():
    return jsonify(
        capture_method=_grab_method["name"],
        screen_size=[_screen["w"], _screen["h"]],
        grim=bool(shutil.which("grim")), scrot=bool(shutil.which("scrot")),
        ydotool=bool(shutil.which("ydotool")), xdotool=bool(shutil.which("xdotool")),
    )
