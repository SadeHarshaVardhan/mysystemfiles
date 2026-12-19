"""AURA Phase 3 - Simulation mode: per-frame obstacle-distance overlay.

Reuses the pure geometry/drawing helpers from sim3u.py (the standalone
CLI prototype) unchanged, and does the same per-frame work as
sim3u.main()'s loop body - minus cv2.imshow/waitKey, since frames are
streamed to the browser by camera_service instead of a native window.

Speed-ups for Raspberry Pi (vs the original version):
  * YOLO runs only every Nth frame; the last detections are reused in between.
  * Frames wider than PROC_WIDTH are downscaled before any work is done.
  * Face recognition results are cached per person for a couple of seconds.
  * result.plot() is gone: it redrew the OLD frame when results were reused.
    Boxes are now drawn directly on the current frame.
  * Optional NCNN model via AURA_SIM_MODEL (much faster than PyTorch on a Pi).

Environment variables:
  AURA_SIM_IMGSZ   YOLO input size            (default 320)
  AURA_SIM_SKIP    run YOLO every N frames    (default 3)
  AURA_SIM_WIDTH   max processing width in px (default 640)
  AURA_SIM_MODEL   path to a model, e.g. yolov8n_ncnn_model (default: sim3u MODEL_PATH)
  AURA_SIM_DEBUG   set to 1 to print per-frame time in ms
"""

import math
import os
import time

import cv2
import numpy as np

import sim3u
from sim3u import (
    BOTTOM_WIDTH_RATIO,
    CONFIDENCE,
    DISTANCE_MARKERS_M,
    HFOV_DEG,
    HORIZON_RATIO,
    MAX_DISTANCE_M,
    MODEL_PATH,
    ORANGE_DISTANCE_M,
    RED_DISTANCE_M,
    TOP_WIDTH_RATIO,
    draw_path_overlay,
    estimate_ground_distance,
    make_path_polygon,
    project_distance_to_y,
)

_BASE_DIR = os.path.dirname(os.path.abspath(sim3u.__file__))
_model_override = os.environ.get("AURA_SIM_MODEL")
if _model_override:
    MODEL_FILE = _model_override if os.path.isabs(_model_override) else os.path.join(_BASE_DIR, _model_override)
else:
    MODEL_FILE = os.path.join(_BASE_DIR, MODEL_PATH)

# Raspberry Pi: run YOLO on the CPU at a small size. Raise AURA_SIM_IMGSZ (e.g. 416 or 640)
# for better accuracy if your Pi keeps up.
IMG_SIZE = int(os.environ.get("AURA_SIM_IMGSZ", "320"))
DETECT_EVERY = max(1, int(os.environ.get("AURA_SIM_SKIP", "3")))
PROC_WIDTH = int(os.environ.get("AURA_SIM_WIDTH", "640"))
DEBUG = os.environ.get("AURA_SIM_DEBUG") == "1"

# Face recognition cache: a recognised person is not re-checked for FACE_TTL_S seconds.
FACE_TTL_S = 2.0
FACE_MATCH_PX = 80  # a cached face is reused if the person's box centre moved less than this

_model = None
_face_service = None

_frame_count = 0
_last_dets = []   # [(x1, y1, x2, y2, class_name, confidence), ...] from the last YOLO run
_face_cache = []  # [[cx, cy, name_or_None, timestamp], ...]


def _get_model():
    global _model
    if _model is None:
        from ultralytics import YOLO
        # task="detect" is needed when loading an exported (e.g. NCNN) model folder
        _model = YOLO(MODEL_FILE, task="detect")
    return _model


def _get_face_service():
    """Lazily imports face_service; cached as False after a failed import
    so a missing cv2.face module doesn't retry on every frame."""
    global _face_service
    if _face_service is False:
        return None
    if _face_service is None:
        try:
            from . import face_service
            _face_service = face_service
        except Exception as exc:
            print("[simulation_service] face recognition unavailable:", exc)
            _face_service = False
            return None
    return _face_service


def _recognize_person(frame, x1, y1, x2, y2):
    """Crops a detected 'person' box and tries to identify them via
    face_service's registered faces. Returns the registered name,
    "Unknown" if a face is visible but not recognized, or None if no
    face is visible in the crop (e.g. back turned to the camera)."""
    face_service = _get_face_service()
    if face_service is None:
        return None

    x1c, y1c = max(0, int(x1)), max(0, int(y1))
    x2c, y2c = min(frame.shape[1], int(x2)), min(frame.shape[0], int(y2))
    if x2c <= x1c or y2c <= y1c:
        return None

    try:
        box, face_crop = face_service.detect_face(frame[y1c:y2c, x1c:x2c])
        if box is None:
            return None
        result = face_service.match(face_crop)
    except Exception:
        return None
    return result["face"]["name"] if result else "Unknown"


def _recognize_person_cached(frame, x1, y1, x2, y2):
    """Same as _recognize_person, but reuses the answer for FACE_TTL_S seconds
    for a person who is still roughly in the same place."""
    now = time.time()
    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0

    _face_cache[:] = [e for e in _face_cache if now - e[3] < FACE_TTL_S]

    for entry in _face_cache:
        if math.hypot(entry[0] - cx, entry[1] - cy) < FACE_MATCH_PX:
            entry[0], entry[1] = cx, cy  # follow the person; timestamp stays so it expires
            return entry[2]

    name = _recognize_person(frame, x1, y1, x2, y2)
    _face_cache.append([cx, cy, name, now])
    return name


def _detect(model, frame):
    """Runs YOLO and returns a plain list of detections (no reference to the frame)."""
    results = model(frame, conf=CONFIDENCE, imgsz=IMG_SIZE, device="cpu", verbose=False)
    result = results[0]
    dets = []
    if result.boxes is not None:
        for box in result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            class_name = model.names[int(box.cls[0])]
            dets.append((x1, y1, x2, y2, class_name, float(box.conf[0])))
    return dets


def process_frame(frame):
    """Mirrors sim3u.main()'s per-frame body. Returns (annotated_frame, status_text)."""
    global _frame_count, _last_dets
    t_start = time.time()

    model = _get_model()

    # Downscale big frames once, up front: everything below gets cheaper.
    if PROC_WIDTH > 0 and frame.shape[1] > PROC_WIDTH:
        scale = PROC_WIDTH / float(frame.shape[1])
        frame = cv2.resize(
            frame, (PROC_WIDTH, int(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA
        )

    height, width = frame.shape[:2]
    center_x = width // 2
    focal_px = (width / 2.0) / math.tan(math.radians(HFOV_DEG) / 2.0)

    # Run YOLO only every DETECT_EVERY frames; reuse the last detections otherwise.
    if _frame_count % DETECT_EVERY == 0:
        _last_dets = _detect(model, frame)
    _frame_count += 1
    detections = _last_dets

    output = frame.copy()

    path_polygon = make_path_polygon(width, height)
    polygon_float = path_polygon.astype(np.float32)
    path_objects = []

    for x1, y1, x2, y2, class_name, confidence in detections:
        foot_x = (x1 + x2) / 2.0
        foot_y = y2
        inside_path = cv2.pointPolygonTest(
            polygon_float, (float(foot_x), float(foot_y)), False
        ) >= 0

        if not inside_path:
            # Thin grey box for objects outside the path (replaces result.plot()).
            cv2.rectangle(output, (int(x1), int(y1)), (int(x2), int(y2)), (180, 180, 180), 1)
            cv2.putText(
                output, "{} {:.2f}".format(class_name, confidence),
                (int(x1), max(12, int(y1) - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, (180, 180, 180), 1, cv2.LINE_AA,
            )
            continue

        distance_m = estimate_ground_distance(foot_y, height, focal_px)
        if distance_m is None or distance_m > MAX_DISTANCE_M:
            continue

        path_objects.append(
            (x1, y1, x2, y2, class_name, confidence, distance_m, foot_x, foot_y)
        )

    closest_distance = min((item[6] for item in path_objects), default=None)
    if closest_distance is None:
        path_color = (0, 255, 0)
        status_text = "GREEN - NO OBJECT DETECTED IN PATH"
    elif closest_distance <= RED_DISTANCE_M:
        path_color = (0, 0, 255)
        status_text = "RED - STOP! OBJECT AT {:.2f} m".format(closest_distance)
    elif closest_distance <= ORANGE_DISTANCE_M:
        path_color = (0, 165, 255)
        status_text = "ORANGE - CAUTION! OBJECT AT {:.2f} m".format(closest_distance)
    else:
        path_color = (0, 255, 0)
        status_text = "GREEN - OBJECT AT SAFE DISTANCE ({:.2f} m)".format(closest_distance)

    output = draw_path_overlay(output, path_polygon, path_color)

    top_y = int(height * HORIZON_RATIO)
    cv2.line(output, (center_x, height - 1), (center_x, top_y), (255, 255, 255), 1, cv2.LINE_AA)

    for distance_m in DISTANCE_MARKERS_M:
        marker_y = project_distance_to_y(distance_m, height, focal_px)
        if marker_y is None or not (top_y < marker_y < height):
            continue
        fraction = (height - 1 - marker_y) / max(1.0, height - 1 - top_y)
        bottom_half = width * BOTTOM_WIDTH_RATIO / 2.0
        top_half = width * TOP_WIDTH_RATIO / 2.0
        half_width = bottom_half + (top_half - bottom_half) * fraction
        left_x = max(0, int(center_x - half_width))
        right_x = min(width - 1, int(center_x + half_width))

        cv2.line(output, (left_x, marker_y), (right_x, marker_y), path_color, 1, cv2.LINE_AA)
        cv2.putText(
            output, "{:.1f}m".format(distance_m),
            (min(width - 55, right_x + 5), marker_y - 4),
            cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA,
        )

    for x1, y1, x2, y2, class_name, confidence, distance_m, foot_x, foot_y in path_objects:
        if distance_m <= RED_DISTANCE_M:
            box_color = (0, 0, 255)
            warning = "STOP"
        elif distance_m <= ORANGE_DISTANCE_M:
            box_color = (0, 165, 255)
            warning = "CAUTION"
        else:
            box_color = (0, 255, 0)
            warning = "SAFE"

        display_name = class_name
        if class_name == "person":
            face_name = _recognize_person_cached(frame, x1, y1, x2, y2)
            if face_name:
                display_name = face_name

        label = "{} {:.2f} | {:.2f}m | {}".format(display_name, confidence, distance_m, warning)
        cv2.rectangle(output, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 2)
        label_y = int(y1) - 10 if y1 > 25 else int(y1) + 22
        cv2.putText(
            output, label, (int(x1), label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_color, 2, cv2.LINE_AA,
        )
        cv2.circle(output, (int(foot_x), int(foot_y)), 4, (255, 255, 255), -1)

    cv2.putText(
        output, "AURA AI VISION - YOLOv8n", (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
    )
    cv2.putText(output, status_text, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, path_color, 2, cv2.LINE_AA)
    cv2.putText(
        output, "Objects in path: {}".format(len(path_objects)), (10, 88),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
    )

    if DEBUG:
        print("[simulation_service] frame ms:", int((time.time() - t_start) * 1000))

    return output, status_text
