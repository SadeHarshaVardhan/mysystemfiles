"""CrowPanel bridge: lets an ESP32 CrowPanel show the Pi screen and send touches.

Routes (added to the Aura Flask app):
  /screen.jpg                 the Pi screen as an 800x480 JPEG
  /touch?x=400&y=240          click at that CrowPanel position (800x480)
  /touch?x=400&y=240&b=right  right click
  /crowpanel/status           quick check page (shows which tools were found)

Works on the Raspberry Pi and on a Windows laptop.
  Pi (install once):  sudo apt install -y grim scrot xdotool ydotool
    Pi OS default desktop (Wayland) -> grim + ydotool.  Older X11 desktop -> scrot + xdotool.
  Windows (install once):  pip install mss      (clicks use built-in Windows calls)
"""

import glob
import os
import shutil
import struct
import subprocess
import sys
import threading
import time

import cv2
import numpy as np
from flask import Blueprint, Response, jsonify, request

crowpanel = Blueprint("crowpanel", __name__)

IS_WINDOWS = sys.platform.startswith("win")
if IS_WINDOWS:
    import ctypes
    try:
        ctypes.windll.user32.SetProcessDPIAware()      # screen picture and mouse use the same real pixels
    except Exception:
        pass

PANEL_W, PANEL_H = 800, 480
JPEG_QUALITY = int(os.getenv("AURA_CROWPANEL_QUALITY", "45"))
CACHE_SECONDS = 0.15                      # several requests in a moment share one capture

_lock = threading.Lock()
_cache = {"time": 0.0, "jpeg": None}
_screen = {"w": 0, "h": 0}               # real size of the Pi screen, found from the last capture
_grab_method = {"name": None}


def _env():
    env = dict(os.environ)
    if IS_WINDOWS:
        return env
    env.setdefault("DISPLAY", ":0")
    env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
    if "WAYLAND_DISPLAY" not in env:
        socks = [s for s in sorted(glob.glob(os.path.join(env["XDG_RUNTIME_DIR"], "wayland-*")))
                 if not s.endswith(".lock")]
        env["WAYLAND_DISPLAY"] = os.path.basename(socks[0]) if socks else "wayland-0"
    return env


_errors = {}                                    # last problem per capture tool, shown on /crowpanel/status
_grim_scale = {"v": 1.0}                        # grim -s factor; set below 1 on very big screens (4K) so frames stay fast


def _grab_grim():
    if not shutil.which("grim"):
        return None
    # ppm first: needs no jpeg/png support inside grim and is the fastest; png as a second try
    for kind in ("ppm", "png"):
        cmd = ["grim"]
        if _grim_scale["v"] < 1.0:
            cmd += ["-s", "{:.4f}".format(_grim_scale["v"])]
        cmd += ["-t", kind, "-"]
        try:
            out = subprocess.run(cmd, env=_env(), capture_output=True, timeout=8)
        except Exception as exc:
            _errors["grim"] = "{}: {}".format(kind, exc)
            continue
        if out.returncode != 0 or not out.stdout:
            _errors["grim"] = "{}: {}".format(kind, out.stderr.decode("utf-8", "ignore").strip()[:200] or "no output")
            continue
        frame = cv2.imdecode(np.frombuffer(out.stdout, np.uint8), cv2.IMREAD_COLOR)
        if frame is not None:
            _errors.pop("grim", None)
            if frame.shape[1] > 2000 and _grim_scale["v"] == 1.0:
                _grim_scale["v"] = 1600.0 / frame.shape[1]    # 3840 wide -> 1600 wide from the next frame on
            return frame
        _errors["grim"] = "{}: could not read the picture".format(kind)
    return None


def _grab_scrot():
    if not shutil.which("scrot"):
        return None
    path = "/dev/shm/aura_crowpanel.jpg"          # RAM, not the SD card
    res = subprocess.run(["scrot", "-o", "-q", "90", path], env=_env(), capture_output=True, timeout=5)
    if res.returncode != 0 or not os.path.exists(path):
        return None
    frame = cv2.imread(path)
    if frame is not None and float(frame.std()) < 2.0:      # scrot on a Wayland desktop gives a flat blank picture
        _errors["scrot"] = "blank picture (this desktop is Wayland, use grim)"
        return None
    return frame


def _grab_mss():
    try:
        import mss
    except ImportError:
        return None
    with mss.mss() as grabber:                         # main monitor
        shot = np.array(grabber.grab(grabber.monitors[1]))
    return cv2.cvtColor(shot, cv2.COLOR_BGRA2BGR)


def _grab_screen():
    methods = {"grim": _grab_grim, "scrot": _grab_scrot, "mss": _grab_mss}
    order = [_grab_method["name"]] if _grab_method["name"] else ["grim", "scrot", "mss"]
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


_uinput = {"fd": None, "failed": False}
_UABS_MAX = 65535


def _uinput_open():
    """Make a virtual mouse (absolute position + buttons) through /dev/uinput. No apt package needed.
    Needs permission once per boot:  sudo chmod 666 /dev/uinput"""
    if _uinput["fd"] is not None:
        return _uinput["fd"]
    if _uinput["failed"]:
        return None
    import fcntl
    try:
        fd = os.open("/dev/uinput", os.O_WRONLY | os.O_NONBLOCK)
        fcntl.ioctl(fd, 0x40045564, 1)            # UI_SET_EVBIT EV_KEY
        fcntl.ioctl(fd, 0x40045564, 3)            # UI_SET_EVBIT EV_ABS
        fcntl.ioctl(fd, 0x40045565, 0x110)        # UI_SET_KEYBIT BTN_LEFT
        fcntl.ioctl(fd, 0x40045565, 0x111)        # UI_SET_KEYBIT BTN_RIGHT
        fcntl.ioctl(fd, 0x40045567, 0)            # UI_SET_ABSBIT ABS_X
        fcntl.ioctl(fd, 0x40045567, 1)            # UI_SET_ABSBIT ABS_Y
        absmax = [0] * 64
        absmax[0] = absmax[1] = _UABS_MAX
        dev = struct.pack("80sHHHHi", b"aura-crowpanel-mouse", 0x03, 0x1234, 0x5678, 1, 0)
        dev += struct.pack("64i", *absmax) + struct.pack("64i", *([0] * 64)) * 3   # absmax, absmin, absfuzz, absflat
        os.write(fd, dev)
        fcntl.ioctl(fd, 0x5501)                   # UI_DEV_CREATE
        time.sleep(0.5)                           # let the desktop notice the new mouse
        _uinput["fd"] = fd
        return fd
    except Exception:
        _uinput["failed"] = True
        return None


def _uinput_event(fd, etype, code, value):
    sec, usec = divmod(int(time.time() * 1000000), 1000000)
    os.write(fd, struct.pack("llHHi", sec, usec, etype, code, value))


def _click_uinput(x, y, right=False):
    fd = _uinput_open()
    if fd is None or not _screen["w"]:
        return None
    ax = int(x * _UABS_MAX / max(1, _screen["w"] - 1))
    ay = int(y * _UABS_MAX / max(1, _screen["h"] - 1))
    button = 0x111 if right else 0x110
    _uinput_event(fd, 3, 0, ax)                   # ABS_X
    _uinput_event(fd, 3, 1, ay)                   # ABS_Y
    _uinput_event(fd, 0, 0, 0)                    # sync
    time.sleep(0.03)
    _uinput_event(fd, 1, button, 1)               # press
    _uinput_event(fd, 0, 0, 0)
    time.sleep(0.03)
    _uinput_event(fd, 1, button, 0)               # release
    _uinput_event(fd, 0, 0, 0)
    return "uinput"


def _click(x, y, right=False):
    """Move the mouse and click. Returns the tool name used, or None."""
    if IS_WINDOWS:
        user32 = ctypes.windll.user32
        down, up = (0x0008, 0x0010) if right else (0x0002, 0x0004)   # right / left button
        user32.SetCursorPos(int(x), int(y))
        user32.mouse_event(down, 0, 0, 0, 0)
        user32.mouse_event(up, 0, 0, 0, 0)
        return "windows"
    env = _env()
    wayland = _grab_method["name"] == "grim"
    if wayland and shutil.which("ydotool"):
        button = "0xC1" if right else "0xC0"        # right / left click (press + release)
        subprocess.run(["ydotool", "mousemove", "-a", "-x", str(x), "-y", str(y)], env=env, timeout=3)
        subprocess.run(["ydotool", "click", button], env=env, timeout=3)
        return "ydotool"
    if wayland:
        tool = _click_uinput(x, y, right)            # no ydotool: click through /dev/uinput
        if tool:
            return tool
    if shutil.which("xdotool"):
        subprocess.run(["xdotool", "mousemove", str(x), str(y), "click", "3" if right else "1"],
                       env=env, timeout=3)
        return "xdotool"
    return None


@crowpanel.route("/screen.jpg")
def screen_jpg():
    data = current_jpeg()
    if data is None:
        return Response("screen capture failed - install grim (Pi Wayland), scrot (Pi X11) or pip install mss (Windows)", status=503)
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
        return jsonify(ok=False, error="Wayland click: run  sudo chmod 666 /dev/uinput  (or install ydotool). X11: install xdotool"), 500
    return jsonify(ok=True, x=point[0], y=point[1], tool=tool)


def _has_mss():
    try:
        import mss  # noqa: F401
        return True
    except ImportError:
        return False


@crowpanel.route("/crowpanel/status")
def status():
    return jsonify(
        capture_method=_grab_method["name"],
        screen_size=[_screen["w"], _screen["h"]],
        errors=_errors, grim_scale=_grim_scale["v"],
        grim=bool(shutil.which("grim")), scrot=bool(shutil.which("scrot")), mss=_has_mss(), platform=sys.platform,
        ydotool=bool(shutil.which("ydotool")), xdotool=bool(shutil.which("xdotool")),
    )
