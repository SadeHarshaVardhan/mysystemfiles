import cv2
import numpy as np
import math
import time
import serial                          # NEW: serial link to Arduino
from ultralytics import YOLO

# ============================================================
# AURA AI VISION - RASPBERRY PI VERSION
# Original sim3u.py logic preserved + serial motor control.
# Sends STOP / GO / SLOW / LEFT / RIGHT to Arduino Uno.
# ============================================================

# Camera settings
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720

# Lens-to-surface height (metres). Set this to the measured
# height above the surface whose distance you want to estimate.
CAMERA_HEIGHT_M = 0.20

# Camera tilt DOWN from horizontal, in degrees. Measure physically.
CAMERA_PITCH_DEG = 20.0

# Approximate horizontal field of view; calibrate for accuracy.
HFOV_DEG = 60.0

# YOLO settings
MODEL_PATH = "yolov8n.pt"
CONFIDENCE = 0.40

# Visual path region (this trapezoid is an image ROI, not
# automatically detected free space or a real-world lane).
HORIZON_RATIO = 0.45
BOTTOM_WIDTH_RATIO = 0.90
TOP_WIDTH_RATIO = 0.10

# Distance and warning settings
RED_DISTANCE_M = 0.5       # Red: object at or closer than 0.5 m
ORANGE_DISTANCE_M = 1.0    # Orange: object farther than 0.5 m, up to 1.0 m
MAX_DISTANCE_M = 2.0       # Ignore detections estimated beyond 2 m
DISTANCE_MARKERS_M = [0.5, 1.0, 1.5, 2.0]
MIN_DOWNWARD_ANGLE_DEG = 0.5

WINDOW_NAME = "AURA AI Vision"

# ============================================================
# NEW: SERIAL LINK TO ARDUINO UNO
# Check port with: ls /dev/tty*
# Usually /dev/ttyACM0 (Uno) or /dev/ttyUSB0 (some clones).
# ============================================================
ARDUINO_PORT = "/dev/ttyACM0"
BAUD_RATE = 9600
KEEPALIVE_S = 0.5          # resend same command every 0.5 s (beats watchdog)


def make_path_polygon(width, height):
    """Create a visual trapezoid representing the candidate path region."""
    center_x = width // 2
    top_y = int(height * HORIZON_RATIO)
    bottom_y = height - 1
    bottom_half = int(width * BOTTOM_WIDTH_RATIO / 2)
    top_half = int(width * TOP_WIDTH_RATIO / 2)

    return np.array([
        [center_x - bottom_half, bottom_y],
        [center_x - top_half, top_y],
        [center_x + top_half, top_y],
        [center_x + bottom_half, bottom_y],
    ], dtype=np.int32)


def estimate_ground_distance(pixel_y, image_height, focal_px):
    """Estimate horizontal distance to a point assumed to touch a flat surface."""
    cy = image_height / 2.0
    image_ray_angle = math.atan((pixel_y - cy) / focal_px)
    depression_angle = math.radians(CAMERA_PITCH_DEG) + image_ray_angle
    angle_deg = math.degrees(depression_angle)

    if angle_deg <= MIN_DOWNWARD_ANGLE_DEG or angle_deg >= 89.0:
        return None

    distance = CAMERA_HEIGHT_M / math.tan(depression_angle)
    if not math.isfinite(distance) or distance <= 0:
        return None
    return distance


def project_distance_to_y(distance_m, image_height, focal_px):
    """Project a ground distance onto an image row using the same camera model."""
    if distance_m <= 0:
        return None

    cy = image_height / 2.0
    depression_angle = math.atan(CAMERA_HEIGHT_M / distance_m)
    image_ray_angle = depression_angle - math.radians(CAMERA_PITCH_DEG)
    pixel_y = cy + focal_px * math.tan(image_ray_angle)

    if not math.isfinite(pixel_y):
        return None
    return int(round(pixel_y))


def draw_path_overlay(image, polygon, color):
    overlay = image.copy()
    cv2.fillPoly(overlay, [polygon], color)
    image = cv2.addWeighted(overlay, 0.22, image, 0.78, 0)
    cv2.polylines(image, [polygon], True, color, 2, cv2.LINE_AA)
    return image


# ============================================================
# NEW: SERIAL HELPERS
# ============================================================
def setup_serial():
    """Open serial port to Arduino. Returns None on failure."""
    try:
        ser = serial.Serial(
            port=ARDUINO_PORT,
            baudrate=BAUD_RATE,
            timeout=1,
            dsrdtr=False,
            rtscts=False,
        )
        # Opening the port resets the Uno -> wait for boot.
        time.sleep(2)
        # Flush any boot noise
        ser.reset_input_buffer()
        print(f"Serial connected on {ARDUINO_PORT}")
        return ser
    except serial.SerialException as e:
        print(f"WARNING: motor serial not available ({e}).")
        print("Vision will run, but motors will not move.")
        print("Check: port name, 'dialout' group membership, USB cable.")
        return None


def send_command(ser, cmd):
    """Send one line command to Arduino; ignore write errors."""
    if ser is None or not ser.is_open:
        return
    try:
        ser.write((cmd + "\n").encode())
    except serial.SerialException:
        pass


def drain_arduino_messages(ser):
    """Read and print any status lines the Arduino printed (non-blocking)."""
    if ser is None or not ser.is_open:
        return
    try:
        while ser.in_waiting > 0:
            line = ser.readline().decode(errors="ignore").strip()
            if line:
                print(f"[Arduino] {line}")
    except serial.SerialException:
        pass


def main():
    print("Loading YOLO model...")
    model = YOLO(MODEL_PATH)

    # NEW: connect to Arduino BEFORE opening the camera
    ser = setup_serial()

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        print("ERROR: Camera not detected. Check CAMERA_INDEX or camera permissions.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, FRAME_WIDTH)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, FRAME_HEIGHT)
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, FRAME_WIDTH, FRAME_HEIGHT)

    previous_time = time.time()
    smoothed_fps = 0.0

    # NEW: state for serial command throttling
    last_sent_cmd = None
    last_cmd_time = 0.0
    motor_cmd = "STOP"

    print("AURA AI Vision started. Press Q or ESC to quit.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                print("ERROR: Could not read a frame from the camera.")
                break

            height, width = frame.shape[:2]
            center_x = width // 2
            focal_px = (width / 2.0) / math.tan(math.radians(HFOV_DEG) / 2.0)

            results = model(frame, conf=CONFIDENCE, verbose=False)
            result = results[0]
            output = result.plot()

            path_polygon = make_path_polygon(width, height)
            polygon_float = path_polygon.astype(np.float32)
            path_objects = []

            if result.boxes is not None:
                for box in result.boxes:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    class_id = int(box.cls[0])
                    class_name = model.names[class_id]
                    confidence = float(box.conf[0])

                    # Approximate ground-contact point: bottom-centre of box.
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
            # Three distance-based warning levels:
            # RED    : distance <= 0.5 m
            # ORANGE : 0.5 m < distance <= 1.0 m
            # GREEN  : distance > 1.0 m, or no detected object in the ROI
            if closest_distance is None:
                path_color = (0, 255, 0)
                status_text = "GREEN - NO OBJECT DETECTED IN PATH"
            elif closest_distance <= RED_DISTANCE_M:
                path_color = (0, 0, 255)
                status_text = f"RED - STOP! OBJECT AT {closest_distance:.2f} m"
            elif closest_distance <= ORANGE_DISTANCE_M:
                path_color = (0, 165, 255)
                status_text = f"ORANGE - CAUTION! OBJECT AT {closest_distance:.2f} m"
            else:
                path_color = (0, 255, 0)
                status_text = f"GREEN - OBJECT AT SAFE DISTANCE ({closest_distance:.2f} m)"

            # ============================================================
            # NEW: DECIDE MOTOR COMMAND FROM VISION STATE
            # RED    -> STOP   (object right in front)
            # ORANGE -> LEFT   (slow pivot to avoid)
            # GREEN + object at 1-2m -> SLOW (creep forward)
            # GREEN + no object       -> GO   (drive forward)
            # ============================================================
            if path_color == (0, 0, 255):                 # RED
                motor_cmd = "STOP"
            elif path_color == (0, 165, 255):             # ORANGE
                motor_cmd = "LEFT"
            else:                                          # GREEN
                if closest_distance is None:
                    motor_cmd = "GO"
                else:
                    motor_cmd = "SLOW"

            # Send immediately on change; otherwise resend every KEEPALIVE_S
            # (Arduino watchdog stops motors if Pi goes silent).
            now = time.time()
            if (motor_cmd != last_sent_cmd
                    or (now - last_cmd_time) > KEEPALIVE_S):
                send_command(ser, motor_cmd)
                last_sent_cmd = motor_cmd
                last_cmd_time = now

            # NEW: print any IR / status messages coming back from Arduino
            drain_arduino_messages(ser)

            output = draw_path_overlay(output, path_polygon, path_color)

            top_y = int(height * HORIZON_RATIO)
            cv2.line(output, (center_x, height - 1), (center_x, top_y),
                     (255, 255, 255), 1, cv2.LINE_AA)

            # Draw distance rungs projected from the camera geometry.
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

                cv2.line(output, (left_x, marker_y), (right_x, marker_y),
                         path_color, 1, cv2.LINE_AA)
                cv2.putText(output, f"{distance_m:.1f}m",
                            (min(width - 55, right_x + 5), marker_y - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                            (255, 255, 255), 1, cv2.LINE_AA)

            # Highlight detections whose foot point is inside the path ROI.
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

                label = f"{class_name} {confidence:.2f} | {distance_m:.2f}m | {warning}"

                cv2.rectangle(output, (int(x1), int(y1)), (int(x2), int(y2)), box_color, 2)
                label_y = int(y1) - 10 if y1 > 25 else int(y1) + 22
                cv2.putText(output, label, (int(x1), label_y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.52,
                            box_color, 2, cv2.LINE_AA)
                cv2.circle(output, (int(foot_x), int(foot_y)), 4, (255, 255, 255), -1)

            current_time = time.time()
            delta = current_time - previous_time
            previous_time = current_time
            if delta > 0:
                instant_fps = 1.0 / delta
                smoothed_fps = instant_fps if smoothed_fps == 0 else (
                    0.9 * smoothed_fps + 0.1 * instant_fps
                )

            cv2.putText(output, "AURA AI VISION - YOLOv8n", (10, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            cv2.putText(output, status_text, (10, 58),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.58, path_color, 2, cv2.LINE_AA)
            cv2.putText(output,
                        f"FPS: {smoothed_fps:.1f} | Objects in path: {len(path_objects)}",
                        (10, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)
            # NEW: show current motor command on screen
            cv2.putText(output, f"MOTOR: {motor_cmd}", (10, 118),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow(WINDOW_NAME, output)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q") or key == 27:
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()
        # NEW: send final STOP and close serial cleanly
        if ser is not None and ser.is_open:
            send_command(ser, "STOP")
            time.sleep(0.1)
            ser.close()
            print("Serial port closed.")


if __name__ == "__main__":
    main()