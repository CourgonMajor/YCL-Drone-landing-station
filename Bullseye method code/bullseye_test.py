"""Test the pad bullseye, small drone bullseye, HC-SR04, and Nano switches."""
import urllib.parse
import datetime
import argparse
import json
import math
import time

import cv2
import numpy as np
import serial

# Firebase configuration
FIREBASE_API_KEY = "YOUR_FIREBASE_API_KEY"

FIREBASE_DB_URL = (
    "https://skydock-e289f-default-rtdb."
    "asia-southeast1.firebasedatabase.app"
)
PAD_DIAMETER_MM = 300.0
CENTER_TOLERANCE_MM = 20.0
SWITCH_PINS = (2, 3, 4, 5)
LOCAL_CONTRAST = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
RING_ANGLES = np.deg2rad(np.arange(0, 360, 10, dtype=np.float32))
RING_COS, RING_SIN = np.cos(RING_ANGLES), np.sin(RING_ANGLES)


def sample_ring(gray, cx, cy, radius, fraction):
    xs = cx + radius * fraction * RING_COS
    ys = cy + radius * fraction * RING_SIN
    x0, y0 = np.floor(xs).astype(np.int32), np.floor(ys).astype(np.int32)
    valid = (x0 >= 0) & (y0 >= 0) & (x0 + 1 < gray.shape[1]) & (y0 + 1 < gray.shape[0])
    if np.count_nonzero(valid) < 24:
        return None
    x0, y0 = x0[valid], y0[valid]
    fx, fy = xs[valid] - x0, ys[valid] - y0
    top = gray[y0, x0] * (1.0 - fx) + gray[y0, x0 + 1] * fx
    bottom = gray[y0 + 1, x0] * (1.0 - fx) + gray[y0 + 1, x0 + 1] * fx
    return float(np.median(top * (1.0 - fy) + bottom * fy))


def ring_contrast(gray, cx, cy, radius):
    levels = [sample_ring(gray, cx, cy, radius, f) for f in (0.25, 0.48, 0.70, 0.91)]
    if any(value is None for value in levels):
        return None
    a, b, c, d = levels
    return min(a - b, c - b, c - d)


def refine_marker_center(gray, cx, cy, radius):
    """Refine a circle center to subpixel precision using its concentric rings."""
    best_x, best_y = float(cx), float(cy)
    best_score = ring_contrast(gray, best_x, best_y, radius)
    if best_score is None:
        return best_x, best_y
    extent = max(2, round(radius * 0.12))
    step = max(1, round(radius * 0.03))
    for oy in range(-extent, extent + 1, step):
        for ox in range(-extent, extent + 1, step):
            x, y = cx + ox, cy + oy
            score = ring_contrast(gray, x, y, radius)
            if score is not None and score > best_score:
                best_x, best_y, best_score = float(x), float(y), score
    base_x, base_y = best_x, best_y
    for oy in (-0.5, 0.0, 0.5):
        for ox in (-0.5, 0.0, 0.5):
            x, y = base_x + ox, base_y + oy
            score = ring_contrast(gray, x, y, radius)
            if score is not None and score > best_score:
                best_x, best_y, best_score = x, y, score
    return best_x, best_y


def make_marker_template(frame, marker):
    """Capture the small target's printed rings for fast frame-to-frame tracking."""
    cx, cy, radius, _ = marker
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    half = max(8, round(radius * 1.15))
    center_x, center_y = round(cx), round(cy)
    x0, y0 = center_x - half, center_y - half
    x1, y1 = center_x + half + 1, center_y + half + 1
    if x0 < 0 or y0 < 0 or x1 > gray.shape[1] or y1 > gray.shape[0]:
        return None
    patch = cv2.medianBlur(gray[y0:y1, x0:x1], 3)
    return patch.copy()


def subpixel_match_peak(response, x, y):
    """Estimate the match peak to fractional pixels using a 1D parabola."""
    offset_x = offset_y = 0.0
    if 0 < x < response.shape[1] - 1:
        left, center, right = response[y, x - 1], response[y, x], response[y, x + 1]
        denom = float(left - 2.0 * center + right)
        if abs(denom) > 1e-6:
            offset_x = float(np.clip(0.5 * (left - right) / denom, -0.5, 0.5))
    if 0 < y < response.shape[0] - 1:
        above, center, below = response[y - 1, x], response[y, x], response[y + 1, x]
        denom = float(above - 2.0 * center + below)
        if abs(denom) > 1e-6:
            offset_y = float(np.clip(0.5 * (above - below) / denom, -0.5, 0.5))
    return x + offset_x, y + offset_y


def detect_pad_in_roi(gray, pad_roi):
    """Find the actual outer circle inside the user-selected pad box."""
    rx, ry, rw, rh = map(int, pad_roi)
    if rw < 20 or rh < 20:
        return None
    frame_h, frame_w = gray.shape
    x0, y0 = max(0, rx), max(0, ry)
    x1, y1 = min(frame_w, rx + rw), min(frame_h, ry + rh)
    roi = gray[y0:y1, x0:x1]
    if roi.size == 0:
        return None

    roi = LOCAL_CONTRAST.apply(cv2.medianBlur(roi, 5))
    expected_radius = min(roi.shape) * 0.5
    min_radius = max(8, int(expected_radius * 0.55))
    max_radius = max(min_radius + 1, int(expected_radius * 1.12))
    circles = cv2.HoughCircles(
        roi, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=max(12, int(expected_radius * 0.5)),
        param1=100, param2=25,
        minRadius=min_radius, maxRadius=max_radius,
    )
    if circles is None:
        return None

    cx_roi, cy_roi = roi.shape[1] / 2.0, roi.shape[0] / 2.0
    candidates = []
    for cx, cy, radius in circles[0]:
        size_error = abs(radius - expected_radius) / max(1.0, expected_radius)
        center_error = math.hypot(cx - cx_roi, cy - cy_roi) / max(1.0, expected_radius)
        if size_error > 0.42 or center_error > 0.48:
            continue
        contrast = ring_contrast(roi, cx, cy, radius)
        pattern_score = contrast if contrast is not None else 0.0
        candidates.append((pattern_score, -size_error, -center_error, cx, cy, radius))
    if not candidates:
        return None

    pattern_score, _, _, cx, cy, radius = max(candidates)
    # Center the yellow reference on the actual outer edge. Using the inner
    # rings here could bias the pad center if the printed pad has extra marks.
    grad_x = cv2.Sobel(roi, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(roi, cv2.CV_32F, 0, 1, ksize=3)
    edge = cv2.magnitude(grad_x, grad_y)
    extent = max(2, round(radius * 0.04))
    angles = np.deg2rad(np.arange(0, 360, 5))
    best_center = (float(cx), float(cy))
    best_edge_score = -1.0
    for oy in range(-extent, extent + 1):
        for ox in range(-extent, extent + 1):
            samples = []
            for angle in angles:
                values = []
                for dr in (-2, -1, 0, 1, 2):
                    x = round(cx + ox + (radius + dr) * math.cos(angle))
                    y = round(cy + oy + (radius + dr) * math.sin(angle))
                    if 0 <= x < edge.shape[1] and 0 <= y < edge.shape[0]:
                        values.append(edge[y, x])
                if values:
                    samples.append(max(values))
            score = float(np.median(samples)) if len(samples) >= 48 else -1.0
            if score > best_edge_score:
                best_center, best_edge_score = (float(cx + ox), float(cy + oy)), score
    cx, cy = best_center
    return (cx + x0, cy + y0, float(radius), float(pattern_score))


def detect_markers(frame, pad_roi=None, previous_pad=None, previous_drone=None, target_template=None):
    """Find the selected pad's center, then the small concentric target inside it."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    if previous_pad is not None:
        pad = previous_pad
    else:
        if pad_roi is None:
            return None, None
        pad = detect_pad_in_roi(gray, pad_roi)
        if pad is None:
            return None, None

    px, py, pr, _ = pad
    margin = int(pr * 1.02)
    left, top = max(0, int(px) - margin), max(0, int(py) - margin)
    right, bottom = min(w, int(px) + margin + 1), min(h, int(py) + margin + 1)
    # Apply lighting normalization only in the selected pad crop, not the
    # full camera frame, to preserve speed while improving local contrast.
    crop = gray[top:bottom, left:right]
    if crop.size == 0:
        return pad, None

    if target_template is not None and previous_drone is not None:
        track_gray = cv2.medianBlur(crop, 3)
        predicted_x = previous_drone[0] - left
        predicted_y = previous_drone[1] - top
        search_radius = max(36, round(previous_drone[2] * 4.0))
        half_w = target_template.shape[1] // 2
        half_h = target_template.shape[0] // 2
        sx = max(0, int(predicted_x - search_radius - half_w))
        sy = max(0, int(predicted_y - search_radius - half_h))
        ex = min(track_gray.shape[1], int(predicted_x + search_radius + half_w + 1))
        ey = min(track_gray.shape[0], int(predicted_y + search_radius + half_h + 1))
        search = track_gray[sy:ey, sx:ex]
        if search.shape[0] >= target_template.shape[0] and search.shape[1] >= target_template.shape[1]:
            response = cv2.matchTemplate(search, target_template, cv2.TM_CCOEFF_NORMED)
            _, match_score, _, match_location = cv2.minMaxLoc(response)
            if match_score >= 0.45:
                match_x, match_y = subpixel_match_peak(response, *match_location)
                local_x = sx + match_x + half_w
                local_y = sy + match_y + half_h
                marker_radius = previous_drone[2]
                ring_score = ring_contrast(crop, local_x, local_y, marker_radius)
                if ring_score is not None and ring_score >= 22:
                    local_x, local_y = refine_marker_center(crop, local_x, local_y, marker_radius)
                    return pad, (local_x + left, local_y + top, marker_radius, ring_score)

    crop = cv2.medianBlur(crop, 5)
    crop = LOCAL_CONTRAST.apply(crop)
    crop = cv2.medianBlur(crop, 3)
    rmin, rmax = max(4, int(pr * 0.08)), max(5, int(pr * 0.32))
    circles = cv2.HoughCircles(
        crop, cv2.HOUGH_GRADIENT, dp=1.2,
        minDist=max(6, min(crop.shape) // 100), param1=80, param2=17,
        minRadius=rmin, maxRadius=rmax,
    )
    candidates = []
    if circles is not None:
        for lx, ly, radius in circles[0]:
            x, y = float(lx + left), float(ly + top)
            ratio = radius / pr
            if not 0.10 <= ratio <= 0.34:
                continue
            if math.hypot(x - px, y - py) > pr * 0.95:
                continue
            local_x, local_y = float(lx), float(ly)
            score = ring_contrast(crop, local_x, local_y, radius)
            # Require the printed white/black/white/black ring sequence.
            if score is not None and score >= 22:
                candidates.append((x, y, float(radius), score, local_x, local_y))
    if not candidates:
        return pad, None

    if previous_drone is not None:
        ox, oy, old_r, _ = previous_drone
        near = [p for p in candidates if math.hypot(p[0] - ox, p[1] - oy) <= max(28.0, old_r * 3.0)]
    else:
        near = []
    choices = near or candidates
    selected = min(
        choices,
        key=lambda p: (
            math.hypot(p[0] - previous_drone[0], p[1] - previous_drone[1]) / max(1.0, previous_drone[2])
            if near and previous_drone is not None else 0.0,
            abs(p[2] / pr - 50.0 / PAD_DIAMETER_MM),
            -p[3],
        ),
    )
    local_x, local_y = refine_marker_center(crop, selected[4], selected[5], selected[2])
    return pad, (local_x + left, local_y + top, selected[2], selected[3])


def open_camera(index):
    cap = cv2.VideoCapture(index, cv2.CAP_ANY)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Could not open camera {index}. Close other camera apps, allow camera access, "
            "and try --camera 1 or --camera 2."
        )
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 960)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 540)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


def draw_sensor_panel(frame, reading, fresh):
    height, width = frame.shape[:2]
    top = max(0, height - 150)
    overlay = frame.copy()
    cv2.rectangle(overlay, (10, top), (width - 10, height - 10), (18, 24, 30), -1)
    cv2.addWeighted(overlay, 0.86, frame, 0.14, 0, frame)
    white, muted = (245, 245, 245), (175, 185, 190)
    cv2.putText(frame, "ULTRASONIC", (24, top + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.52, muted, 1, cv2.LINE_AA)
    if not fresh:
        distance_text, color = "NO DATA", (60, 80, 255)
    elif reading.get("distance_cm") is None:
        distance_text, color = "NO ECHO", (0, 190, 255)
    else:
        distance_text, color = f"{float(reading['distance_cm']):.1f} cm", (100, 235, 120)
    cv2.putText(frame, distance_text, (24, top + 78), cv2.FONT_HERSHEY_SIMPLEX, 0.9, color, 2, cv2.LINE_AA)
    grid_x = max(190, int(width * 0.31))
    cv2.putText(frame, "SWITCHES  (green = pressed)", (grid_x, top + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.48, muted, 1, cv2.LINE_AA)
    cell_w = max(48, (width - grid_x - 24 - 24) // 4)
    for i, pin in enumerate(SWITCH_PINS):
        x, y = grid_x + i * (cell_w + 8), top + 46
        pressed = bool(fresh and reading.get(f"sw{pin}", 0))
        cv2.rectangle(frame, (x, y), (x + cell_w, y + 54), (38, 105, 58) if pressed else (55, 63, 69), -1)
        cv2.putText(frame, f"D{pin}", (x + 8, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, white, 1, cv2.LINE_AA)
        state = "PRESSED" if pressed else ("open" if fresh else "--")
        cv2.putText(frame, state, (x + 8, y + 39), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (150, 255, 165) if pressed else white, 1, cv2.LINE_AA)

class FirebaseBridge:

    def __init__(self):
        self.id_token = None
        self.refresh_token = None
        self.token_time = 0
        self.sign_in()

    def sign_in(self):
        url = (
            "https://identitytoolkit.googleapis.com/v1/"
            "accounts:signUp?key=" + FIREBASE_API_KEY
        )

        request = urllib.request.Request(
            url,
            data=json.dumps({
                "returnSecureToken": True
            }).encode(),
            headers={"Content-Type": "application/json"},
            method="POST"
        )

        with urllib.request.urlopen(request, timeout=10) as response:
            result = json.loads(response.read())

        self.id_token = result["idToken"]
        self.refresh_token = result["refreshToken"]
        self.token_time = time.monotonic()

        print("Firebase authentication successful")

    def refresh(self):
        url = (
            "https://securetoken.googleapis.com/v1/token?key="
            + FIREBASE_API_KEY
        )

        data = urllib.parse.urlencode({
            "grant_type": "refresh_token",
            "refresh_token": self.refresh_token
        }).encode()

        request = urllib.request.Request(
            url,
            data=data,
            headers={
                "Content-Type": "application/x-www-form-urlencoded"
            },
            method="POST"
        )

        with urllib.request.urlopen(request, timeout=10) as response:
            result = json.loads(response.read())

        self.id_token = result["id_token"]
        self.refresh_token = result["refresh_token"]
        self.token_time = time.monotonic()

    def upload(self, payload):
        # Refresh before the one-hour ID token expiry.
        if time.monotonic() - self.token_time > 3000:
            self.refresh()

        url = (
            FIREBASE_DB_URL.rstrip("/")
            + "/skydock.json?auth="
            + urllib.parse.quote(self.id_token)
        )

        request = urllib.request.Request(
            url,
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
            method="PUT"
        )

        try:
            with urllib.request.urlopen(request, timeout=5) as response:
                response.read()

        except urllib.error.HTTPError as error:
            if error.code == 401 or error.code == 403:
                self.refresh()

                request = urllib.request.Request(
                    url.split("?auth=")[0]
                    + "?auth="
                    + urllib.parse.quote(self.id_token),
                    data=json.dumps(payload).encode(),
                    headers={"Content-Type": "application/json"},
                    method="PUT"
                )

                with urllib.request.urlopen(request, timeout=5) as response:
                    response.read()
            else:
                raise

def get_esp32_status(esp32_url):
    url = esp32_url.rstrip("/") + "/status"

    with urllib.request.urlopen(url, timeout=2) as response:
        return json.loads(response.read())
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", required=True, help="Nano port: COM5 or /dev/cu.wchusbserial...")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--deadband-mm", type=float, default=CENTER_TOLERANCE_MM)
    args = parser.parse_args()

    cap = open_camera(args.camera)
    nano = None
    last_reading, last_reading_time = None, 0.0
    last_send, last_command = 0.0, ""
    serial_buffer = bytearray()
    last_pad = last_drone = None
    last_drone_time = 0.0
    older_drone = None
    older_drone_time = 0.0
    target_template = None
    target_template_radius = 0.0
    started_at = time.monotonic()
    no_data_reported = False
    try:
        nano = serial.Serial(args.port, 115200, timeout=0.01, write_timeout=0.2)
        time.sleep(2.0)
        nano.reset_input_buffer()
        ok, first_frame = cap.read()
        if not ok:
            raise RuntimeError("The camera stopped returning images")
        if first_frame.shape[1] > 960:
            scale = 960.0 / first_frame.shape[1]
            first_frame = cv2.resize(first_frame, (960, round(first_frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
        selection_window = "Select pad 1: drag a box around the large bullseye, then press ENTER"
        pad_roi = cv2.selectROI(selection_window, first_frame, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(selection_window)
        if pad_roi[2] <= 0 or pad_roi[3] <= 0:
            raise RuntimeError("Pad selection was cancelled. Restart and select pad 1.")
        # The box limits the search area. The yellow center marker is placed
        # on the detected outer circle, not at the box's approximate midpoint.
        first_frame_pending = True

        while True:
            if first_frame_pending:
                frame, first_frame_pending = first_frame, False
            else:
                ok, frame = cap.read()
                if not ok:
                    raise RuntimeError("The camera stopped returning images")
            if frame.shape[1] > 960:
                scale = 960.0 / frame.shape[1]
                frame = cv2.resize(frame, (960, round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)

            waiting = nano.in_waiting
            if waiting:
                serial_buffer.extend(nano.read(waiting))
            while b"\n" in serial_buffer:
                raw, _, rest = serial_buffer.partition(b"\n")
                serial_buffer = bytearray(rest)
                try:
                    data = json.loads(raw.decode("utf-8", errors="ignore").strip())
                    if isinstance(data, dict) and "distance_cm" in data:
                        last_reading, last_reading_time = data, time.monotonic()
                except (ValueError, UnicodeDecodeError):
                    pass
            if len(serial_buffer) > 512:
                serial_buffer.clear()
            if last_reading is None and not no_data_reported and time.monotonic() - started_at > 3:
                print(f"No Nano JSON telemetry on {args.port}. Check the uploaded firmware and close Serial Monitor/Plotter.")
                no_data_reported = True

            now = time.monotonic()
            tracking_drone = None
            if last_drone is not None and now - last_drone_time <= 0.60:
                tx, ty, tr, ts = last_drone
                if older_drone is not None and last_drone_time > older_drone_time:
                    interval = last_drone_time - older_drone_time
                    horizon = min(now - last_drone_time, 0.12)
                    vx = (last_drone[0] - older_drone[0]) / interval
                    vy = (last_drone[1] - older_drone[1]) / interval
                    dx, dy = vx * horizon, vy * horizon
                    max_prediction = max(45.0, tr * 6.0)
                    travel = math.hypot(dx, dy)
                    if travel > max_prediction:
                        scale = max_prediction / travel
                        dx *= scale
                        dy *= scale
                    tx += dx
                    ty += dy
                tracking_drone = (tx, ty, tr, ts)
            pad, detected = detect_markers(frame, pad_roi, last_pad, tracking_drone, target_template)
            if pad is not None:
                last_pad = pad
            if detected is not None:
                if tracking_drone is not None:
                    # Use the current frame directly so the marker does not
                    # trail behind a moving small target.
                    alpha = 1.0
                    detected = (
                        tracking_drone[0] * (1 - alpha) + detected[0] * alpha,
                        tracking_drone[1] * (1 - alpha) + detected[1] * alpha,
                        tracking_drone[2] * (1 - alpha) + detected[2] * alpha,
                        detected[3],
                    )
                older_drone = last_drone
                older_drone_time = last_drone_time
                last_drone, last_drone_time, drone = detected, now, detected
                if target_template is None or abs(detected[2] - target_template_radius) / max(1.0, target_template_radius) > 0.15:
                    target_template = make_marker_template(frame, detected)
                    if target_template is not None:
                        target_template_radius = detected[2]
            elif last_drone is not None and now - last_drone_time <= 0.15:
                drone = last_drone
            else:
                last_drone, drone = None, None
                older_drone = None
                older_drone_time = 0.0

            command = "HOLD"
            rx, ry, rw, rh = pad_roi
            cv2.rectangle(frame, (rx, ry), (rx + rw, ry + rh), (0, 165, 255), 1)
            if pad is not None:
                px, py, pr, _ = pad
                cv2.circle(frame, (round(px), round(py)), round(pr), (0, 255, 255), 2)
                cv2.circle(frame, (round(px), round(py)), 5, (0, 255, 255), -1)
                if drone is not None:
                    dx, dy, dr, _ = drone
                    cv2.circle(frame, (round(dx), round(dy)), round(dr), (0, 220, 0), 2)
                    cv2.circle(frame, (round(dx), round(dy)), 4, (0, 220, 0), -1)
                    # The drone marker gives the local image scale at its own
                    # height, which is more accurate than scaling from the pad
                    # when the marker is above the pad surface.
                    off_x = (dx - px) * 50.0 / (2 * dr)
                    off_y = (dy - py) * 50.0 / (2 * dr)
                    cv2.arrowedLine(frame, (round(px), round(py)), (round(dx), round(dy)), (255, 120, 0), 2)
                    if abs(off_x) <= args.deadband_mm and abs(off_y) <= args.deadband_mm:
                        status, command = "CENTERED - HOLD POSITION", "CENTERED"
                    else:
                        moves = []
                        if abs(off_x) > args.deadband_mm:
                            moves.append(("LEFT" if off_x > 0 else "RIGHT", round(abs(off_x))))
                        if abs(off_y) > args.deadband_mm:
                            moves.append(("UP" if off_y > 0 else "DOWN", round(abs(off_y))))
                        status = "MOVE DRONE: " + " / ".join(f"{direction} {distance} mm" for direction, distance in moves)
                        xm = f"{moves[0][0]}:{moves[0][1]}:mm" if moves else "-"
                        ym = f"{moves[1][0]}:{moves[1][1]}:mm" if len(moves) > 1 else "-"
                        command = f"GUIDE|{xm}|{ym}"
                    cv2.putText(frame, status, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (0, 255, 0), 2)
                    cv2.putText(frame, f"Offset from pad: X {off_x:+.0f} mm  Y {off_y:+.0f} mm", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
                else:
                    cv2.putText(frame, "PAD FOUND - WAITING FOR DRONE MARKER", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
            else:
                cv2.putText(frame, "HOLD - PAD BULLSEYE NOT FOUND", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            draw_sensor_panel(frame, last_reading or {}, last_reading is not None and time.monotonic() - last_reading_time < 1.0)
            now = time.monotonic()
            if command != last_command or now - last_send >= 0.2:
                nano.write((command + "\n").encode("ascii"))
                last_command, last_send = command, now
            cv2.imshow("SkyDock bullseye bench test - press Q to quit", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        if nano:
            try:
                nano.write(b"HOLD\n")
                nano.close()
            except serial.SerialException:
                pass
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()