#!/usr/bin/env python3
"""AURA standalone sim + Uno motor control (two-way).

Camera -> YOLO -> distance overlay -> Arduino Uno via serial.
The Uno also talks BACK: it asks the camera "is it clear?" (CHK) during its
avoidance routine and reports its state/events.

Pi -> Uno : GO SLOW LEFT RIGHT STOP | AVOID | CLR BLK
Uno -> Pi : HELLO | STATE:<x> | EVT:<x> | CHK

Usage:
  python3 sim6u.py --uno /dev/ttyACM0 --mode server --port 8000
  python3 sim6u.py --uno /dev/ttyACM0 --mode local
"""
import argparse, json, math, os, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import cv2, numpy as np

import sim3u
from sim3u import (
    BOTTOM_WIDTH_RATIO, CONFIDENCE, DISTANCE_MARKERS_M, HFOV_DEG, HORIZON_RATIO,
    MAX_DISTANCE_M, MODEL_PATH, ORANGE_DISTANCE_M, RED_DISTANCE_M, TOP_WIDTH_RATIO,
    draw_path_overlay, estimate_ground_distance, make_path_polygon, project_distance_to_y,
)

IMG_SIZE = int(os.environ.get("AURA_SIM_IMGSZ", "320"))
DETECT_EVERY = max(1, int(os.environ.get("AURA_SIM_SKIP", "3")))
PROC_WIDTH = int(os.environ.get("AURA_SIM_WIDTH", "640"))
KEEPALIVE_S = 1.0
JPEG_QUALITY = 80
RED_HOLD_S = 0.6          # camera must see RED this long before asking Uno to AVOID
AVOID_COOLDOWN_S = 3.0    # min gap between camera-triggered AVOIDs
VISION_FRESH_S = 1.0      # vision data older than this is not trusted for CHK
BUSY_TIMEOUT_S = 30.0     # safety: never stay "busy" forever

_BASE = os.path.dirname(os.path.abspath(sim3u.__file__))
_ov = os.environ.get("AURA_SIM_MODEL")
MODEL_FILE = (_ov if os.path.isabs(_ov) else os.path.join(_BASE, _ov)) if _ov else os.path.join(_BASE, MODEL_PATH)

# shared with HTTP server
_lock = threading.Lock()
_latest_jpeg = None
_status = {"status": "INIT", "closest_m": None, "command": "STOP",
           "uno_state": "?", "uno_event": "", "ts": 0.0}
# latest vision verdict, used to answer the Uno's CHK
_vision = {"cdist": None, "ts": 0.0}

_model = None
_fc = 0
_last_dets = []


def get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        _model = YOLO(MODEL_FILE, task="detect")
    return _model


def detect(frame):
    r = get_model()(frame, conf=CONFIDENCE, imgsz=IMG_SIZE, device="cpu", verbose=False)[0]
    out = []
    if r.boxes is not None:
        for b in r.boxes:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            out.append((x1, y1, x2, y2, _model.names[int(b.cls[0])], float(b.conf[0])))
    return out


def process(frame):
    global _fc, _last_dets
    if PROC_WIDTH and frame.shape[1] > PROC_WIDTH:
        s = PROC_WIDTH / frame.shape[1]
        frame = cv2.resize(frame, (PROC_WIDTH, int(frame.shape[0] * s)), interpolation=cv2.INTER_AREA)
    h, w = frame.shape[:2]
    cx = w // 2
    focal = (w / 2.0) / math.tan(math.radians(HFOV_DEG) / 2.0)

    if _fc % DETECT_EVERY == 0:
        _last_dets = detect(frame)
    _fc += 1

    out = frame.copy()
    poly = make_path_polygon(w, h)
    pfloat = poly.astype(np.float32)
    objs = []

    for x1, y1, x2, y2, cls, conf in _last_dets:
        fx, fy = (x1 + x2) / 2.0, y2
        if cv2.pointPolygonTest(pfloat, (float(fx), float(fy)), False) < 0:
            cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (180, 180, 180), 1)
            cv2.putText(out, f"{cls} {conf:.2f}", (int(x1), max(12, int(y1) - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA)
            continue
        d = estimate_ground_distance(fy, h, focal)
        if d is None or d > MAX_DISTANCE_M:
            continue
        objs.append((x1, y1, x2, y2, cls, conf, d, fx, fy))

    closest = min(objs, key=lambda o: o[6], default=None)
    cdist = closest[6] if closest else None
    if cdist is None:
        pcol, stext = (0, 255, 0), "GREEN - CLEAR"
    elif cdist <= RED_DISTANCE_M:
        pcol, stext = (0, 0, 255), f"RED - STOP! {cdist:.2f} m"
    elif cdist <= ORANGE_DISTANCE_M:
        pcol, stext = (0, 165, 255), f"ORANGE - CAUTION {cdist:.2f} m"
    else:
        pcol, stext = (0, 255, 0), f"GREEN - SAFE {cdist:.2f} m"

    out = draw_path_overlay(out, poly, pcol)
    top_y = int(h * HORIZON_RATIO)
    cv2.line(out, (cx, h - 1), (cx, top_y), (255, 255, 255), 1, cv2.LINE_AA)
    for dm in DISTANCE_MARKERS_M:
        my = project_distance_to_y(dm, h, focal)
        if my is None or not (top_y < my < h):
            continue
        frac = (h - 1 - my) / max(1.0, h - 1 - top_y)
        bh = w * BOTTOM_WIDTH_RATIO / 2.0
        th = w * TOP_WIDTH_RATIO / 2.0
        hw = bh + (th - bh) * frac
        lx, rx = max(0, int(cx - hw)), min(w - 1, int(cx + hw))
        cv2.line(out, (lx, my), (rx, my), pcol, 1, cv2.LINE_AA)
        cv2.putText(out, f"{dm:.1f}m", (min(w - 55, rx + 5), my - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)

    for x1, y1, x2, y2, cls, conf, d, fx, fy in objs:
        if d <= RED_DISTANCE_M:
            bc, warn = (0, 0, 255), "STOP"
        elif d <= ORANGE_DISTANCE_M:
            bc, warn = (0, 165, 255), "CAUTION"
        else:
            bc, warn = (0, 255, 0), "SAFE"
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), bc, 2)
        ly = int(y1) - 10 if y1 > 25 else int(y1) + 22
        cv2.putText(out, f"{cls} {conf:.2f} | {d:.2f}m | {warn}", (int(x1), ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.52, bc, 2, cv2.LINE_AA)
        cv2.circle(out, (int(fx), int(fy)), 4, (255, 255, 255), -1)

    cv2.putText(out, "AURA AI VISION - YOLOv8n", (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
    cv2.putText(out, stext, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, pcol, 2, cv2.LINE_AA)
    return out, stext, cdist, (closest[7] if closest else None), w


def camera_verdict():
    """Answer for the Uno's CHK: 'CLR' if path ahead is clear, else 'BLK'."""
    with _lock:
        cdist, ts = _vision["cdist"], _vision["ts"]
    if time.time() - ts > VISION_FRESH_S:
        return "BLK"                      # no fresh vision -> be safe
    if cdist is None or cdist > ORANGE_DISTANCE_M:
        return "CLR"
    return "BLK"


class UnoBridge:
    """Two-way serial link. A reader thread owns the port: it (re)connects,
    parses Uno messages, and answers CHK queries with the camera verdict."""

    def __init__(self, port, baud=9600):
        self.port, self.baud = port, baud
        self._ser = None
        self._wlock = threading.Lock()
        self._last, self._ts = None, 0.0
        self.state = "?"
        self.event = ""
        self._busy_since = 0.0
        self._stop = False
        self._t = threading.Thread(target=self._reader, daemon=True)
        self._t.start()

    # ---- state ----
    @property
    def busy(self):
        if self.state in ("IDLE", "?"):
            return time.time() - self._busy_since < 1.0 and self._busy_since > 0
        if time.time() - self._busy_since > BUSY_TIMEOUT_S:
            return False
        return True

    def mark_busy(self):
        self._busy_since = time.time()

    # ---- writing ----
    def _write(self, text):
        with self._wlock:
            if not (self._ser and self._ser.is_open):
                return False
            try:
                self._ser.write((text + "\n").encode("ascii"))
                self._ser.flush()
                return True
            except Exception as e:
                print("[uno] write", e)
                try: self._ser.close()
                except Exception: pass
                self._ser = None
                return False

    def send(self, cmd):
        """Drive command with de-dup + keepalive."""
        cmd = cmd.strip().upper()
        now = time.time()
        if cmd == self._last and (now - self._ts) < KEEPALIVE_S:
            return
        if self._write(cmd):
            self._last, self._ts = cmd, now

    def send_now(self, raw):
        """Immediate message, no de-dup (AVOID, CLR, BLK)."""
        return self._write(raw.strip().upper())

    # ---- reading ----
    def _connect(self):
        import serial
        ser = serial.Serial(self.port, self.baud, timeout=0.2)
        time.sleep(2.0)                  # Uno resets on open
        ser.reset_input_buffer()
        with self._wlock:
            self._ser = ser
        self._last = None
        print(f"[uno] connected {self.port}")

    def _reader(self):
        while not self._stop:
            if not (self._ser and self._ser.is_open):
                try:
                    self._connect()
                except Exception as e:
                    print("[uno] connect:", e)
                    time.sleep(5.0)
                    continue
            try:
                line = self._ser.readline().decode("ascii", "ignore").strip()
            except Exception as e:
                print("[uno] read", e)
                with self._wlock:
                    try: self._ser.close()
                    except Exception: pass
                    self._ser = None
                continue
            if line:
                self._handle(line)

    def _handle(self, line):
        if line == "CHK":
            v = camera_verdict()
            self.send_now(v)
            print(f"[uno] CHK -> {v}")
        elif line.startswith("STATE:"):
            self.state = line[6:]
            if self.state != "IDLE":
                self._busy_since = time.time()
            else:
                self._busy_since = time.time()   # short grace, see .busy
                self._last = None                # force re-send of drive cmd
            print("[uno]", line)
        elif line.startswith("EVT:"):
            self.event = line[4:]
            print("[uno]", line)
        else:
            print("[uno]", line)

    def close(self):
        self._stop = True
        try:
            self.send_now("STOP")
            time.sleep(0.1)
            if self._ser: self._ser.close()
        except Exception:
            pass


def decide(cdist, cx_obj, w):
    if cdist is None:
        return "GO"
    if cdist <= RED_DISTANCE_M:
        return "STOP"
    if cdist <= ORANGE_DISTANCE_M:
        if cx_obj is not None:
            off = cx_obj - (w / 2.0)
            dz = w * 0.10
            if off < -dz: return "RIGHT"
            if off > dz:  return "LEFT"
        return "SLOW"
    return "GO"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass

    def do_GET(self):
        if self.path == '/':
            html = (b"<!doctype html><html><head><title>AURA</title>"
                    b"<style>body{background:#111;color:#eee;font-family:sans-serif;text-align:center}"
                    b"img{max-width:100%}#s{margin:8px}</style></head>"
                    b"<body><h1>AURA</h1><div id=s>...</div><img src=/stream>"
                    b"<script>setInterval(async()=>{try{const r=await fetch('/status');"
                    b"document.getElementById('s').textContent=await r.text()}catch(e){}},1000)"
                    b"</script></body></html>")
            self.send_response(200)
            self.send_header('Content-Type', 'text/html')
            self.send_header('Content-Length', str(len(html)))
            self.end_headers()
            self.wfile.write(html)
        elif self.path == '/status':
            with _lock: payload = json.dumps(_status).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
        elif self.path == '/stream':
            self.send_response(200)
            self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=frame')
            self.end_headers()
            try:
                while True:
                    with _lock: jpg = _latest_jpeg
                    if jpg is None:
                        time.sleep(0.05); continue
                    self.wfile.write(b'--frame\r\nContent-Type: image/jpeg\r\n'
                                     b'Content-Length: ' + str(len(jpg)).encode() + b'\r\n\r\n' + jpg + b'\r\n')
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError):
                return
        else:
            self.send_error(404)


def main():
    global _latest_jpeg, _status
    ap = argparse.ArgumentParser()
    ap.add_argument('--mode', choices=['local', 'server', 'both'], default='server')
    ap.add_argument('--host', default='0.0.0.0')
    ap.add_argument('--port', type=int, default=8000)
    ap.add_argument('--camera', type=int, default=0)
    ap.add_argument('--uno', default=None)
    ap.add_argument('--uno-baud', type=int, default=9600)
    a = ap.parse_args()

    if a.mode in ('server', 'both'):
        srv = ThreadingHTTPServer((a.host, a.port), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        print(f"[server] http://{a.host}:{a.port}/")

    bridge = UnoBridge(a.uno, a.uno_baud) if a.uno else None
    cap = cv2.VideoCapture(a.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    if not cap.isOpened():
        raise SystemExit(f"no camera {a.camera}")

    print(f"[main] mode={a.mode} uno={a.uno or 'off'}")
    red_since = None
    avoid_ok_at = 0.0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                time.sleep(0.1); continue
            out, stext, cdist, cx_obj, w = process(frame)
            now = time.time()
            cmd = decide(cdist, cx_obj, w)

            # publish vision verdict for Uno's CHK queries
            with _lock:
                _vision["cdist"], _vision["ts"] = cdist, now

            if bridge:
                # camera-triggered avoidance: RED persists -> ask Uno to run routine
                if cdist is not None and cdist <= RED_DISTANCE_M:
                    red_since = red_since or now
                else:
                    red_since = None

                if bridge.busy:
                    pass                              # Uno is manoeuvring; hands off
                else:
                    if (red_since and now - red_since >= RED_HOLD_S and now >= avoid_ok_at):
                        if bridge.send_now("AVOID"):
                            bridge.mark_busy()
                            bridge.state = "STOP"     # optimistic until Uno confirms
                            avoid_ok_at = now + AVOID_COOLDOWN_S
                            red_since = None
                            print("[main] camera RED -> AVOID")
                    else:
                        bridge.send(cmd)

            ustate = bridge.state if bridge else "-"
            uevt = bridge.event if bridge else ""
            cv2.putText(out, f"CMD:{cmd}  UNO:{ustate}  {uevt}", (10, out.shape[0] - 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)

            with _lock:
                _status = {"status": stext, "closest_m": round(cdist, 2) if cdist else None,
                           "command": cmd, "uno_state": ustate, "uno_event": uevt, "ts": now}
                if a.mode in ('server', 'both'):
                    okj, buf = cv2.imencode('.jpg', out, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
                    if okj: _latest_jpeg = buf.tobytes()

            if a.mode in ('local', 'both'):
                cv2.imshow('AURA', out)
                if cv2.waitKey(1) & 0xFF == ord('q'): break
    except KeyboardInterrupt:
        pass
    finally:
        cap.release()
        if bridge:
            bridge.close()
        if a.mode in ('local', 'both'):
            cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
