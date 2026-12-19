"""AURA Phase 3 - Simulation mode: path overlay with distance markers.

YOLO object detection and face recognition are removed for now (they were
too heavy for the Raspberry Pi and made the camera stream lag). This module
only draws the path overlay and distance markers on each camera frame, so
it is very cheap and the video keeps full camera speed.

Reuses the pure geometry/drawing helpers from sim3u.py unchanged.

To add detection back later, fill in get_detections() below. It must return
a list of (x1, y1, x2, y2, class_name, confidence) boxes in frame pixels;
the rest of process_frame() already handles path checks, distance
estimation, colours and labels.
"""

import math

import cv2
import numpy as np

from sim3u import (
    BOTTOM_WIDTH_RATIO,
    DISTANCE_MARKERS_M,
    HFOV_DEG,
    HORIZON_RATIO,
    MAX_DISTANCE_M,
    ORANGE_DISTANCE_M,
    RED_DISTANCE_M,
    TOP_WIDTH_RATIO,
    draw_path_overlay,
    estimate_ground_distance,
    make_path_polygon,
    project_distance_to_y,
)


def get_detections(frame):
    """Placeholder for the object detector. Returns no detections for now.

    Later: return [(x1, y1, x2, y2, class_name, confidence), ...]
    """
    return []


def status_to_command(status_text):
    """Maps the status text returned by process_frame() to the command line
    the Arduino motor controller understands (sent over serial, one per line):

        GREEN  -> "GO"    full speed forward
        ORANGE -> "SLOW"  pulsed slow forward
        RED    -> "STOP"

    The Arduino stops by itself if it hears nothing for 1.5 s, so the caller
    must keep sending the command (several times per second), not just on change.
    Its IR sensors still override everything locally.
    """
    if status_text.startswith("RED"):
        return "STOP"
    if status_text.startswith("ORANGE"):
        return "SLOW"
    return "GO"


def process_frame(frame):
    """Draws the path overlay for one camera frame.
    Returns (annotated_frame, status_text)."""
    height, width = frame.shape[:2]
    center_x = width // 2
    focal_px = (width / 2.0) / math.tan(math.radians(HFOV_DEG) / 2.0)

    output = frame.copy()

    path_polygon = make_path_polygon(width, height)
    polygon_float = path_polygon.astype(np.float32)
    path_objects = []

    for x1, y1, x2, y2, class_name, confidence in get_detections(frame):
        foot_x = (x1 + x2) / 2.0
        foot_y = y2
        inside_path = cv2.pointPolygonTest(
            polygon_float, (float(foot_x), float(foot_y)), False
        ) >= 0
        if not inside_path:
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

        label = "{} {:.2f} | {:.2f}m | {}".format(class_name, confidence, distance_m, warning)
        cv2.rectangle(output, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 2)
        label_y = int(y1) - 10 if y1 > 25 else int(y1) + 22
        cv2.putText(
            output, label, (int(x1), label_y),
            cv2.FONT_HERSHEY_SIMPLEX, 0.52, box_color, 2, cv2.LINE_AA,
        )
        cv2.circle(output, (int(foot_x), int(foot_y)), 4, (255, 255, 255), -1)

    cv2.putText(
        output, "AURA SIMULATION - PATH VIEW", (10, 28),
        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA,
    )
    cv2.putText(output, status_text, (10, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.58, path_color, 2, cv2.LINE_AA)
    cv2.putText(
        output, "Objects in path: {}".format(len(path_objects)), (10, 88),
        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA,
    )

    return output, status_text
