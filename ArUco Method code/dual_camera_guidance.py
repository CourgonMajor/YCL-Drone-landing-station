"""Two-camera ArUco monitor with phone status via an ESP32 access point.

This first version reports image offsets and deliberately displays HOLD. It
does not calculate a safe descent path until both camera views and the pole
clearance zone have been calibrated for the actual installation.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from collections import deque
import time
import threading
import datetime
import urllib.parse
import argparse
import json
import queue
import urllib.error
import urllib.request

import cv2
import numpy as np


ARUCO_DICT = cv2.aruco.DICT_4X4_50
TOP_MARKER_ID = 4
BOTTOM_MARKER_ID = 5
PAD_DIAMETER_MM = 300.0

def find_pad_bullseye(frame, previous=None):
    # Work at half resolution to improve processing speed.
    scale = 0.25

    small = cv2.resize(
        frame,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_AREA
    )

    h, w = small.shape[:2]

    # White paint: low saturation and relatively high brightness.
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)

    white_mask = cv2.inRange(
        hsv,
        np.array([0, 0, 145], dtype=np.uint8),
        np.array([179, 115, 255], dtype=np.uint8)
    )

    # Close small gaps in the white ring.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE,
        (3, 3)
    )

    white_mask = cv2.morphologyEx(
        white_mask,
        cv2.MORPH_CLOSE,
        kernel,
        iterations=1
    )

    contours, hierarchy = cv2.findContours(
        white_mask,
        cv2.RETR_TREE,
        cv2.CHAIN_APPROX_SIMPLE
    )

    if hierarchy is None:
        return None

    hierarchy = hierarchy[0]

    def get_ellipse(contour):
        if len(contour) < 5:
            return None

        try:
            (cx, cy), (axis1, axis2), angle = cv2.fitEllipse(contour)
        except cv2.error:
            return None

        major = max(axis1, axis2)
        minor = min(axis1, axis2)

        if major <= 0 or minor <= 0:
            return None

        # Normalise the angle so it always describes the major axis.
        major_angle = angle if axis1 >= axis2 else angle + 90.0
        major_angle %= 180.0

        return (
            float(cx),
            float(cy),
            float(major),
            float(minor),
            float(major_angle)
        )

    candidates = []
    minimum_area = h * w * 0.001

    for i, outer_contour in enumerate(contours):

        # Only inspect outermost white regions.
        if hierarchy[i][3] != -1:
            continue

        outer_area = cv2.contourArea(outer_contour)

        if outer_area < minimum_area:
            continue

        outer = get_ellipse(outer_contour)

        if outer is None:
            continue

        ox, oy, outer_major, outer_minor, outer_angle = outer

        if outer_minor / outer_major < 0.35:
            continue

        # Find holes inside the outer white circle.
        hole_index = hierarchy[i][2]

        while hole_index != -1:

            hole = get_ellipse(contours[hole_index])

            if hole is not None:
                hx, hy, hole_major, hole_minor, hole_angle = hole

                # The black ring should be about 23/30
                # of the outer white circle's diameter.
                hole_ratio_x = hole_major / outer_major
                hole_ratio_y = hole_minor / outer_minor

                hole_matches = (
                    0.62 <= hole_ratio_x <= 0.90
                    and 0.62 <= hole_ratio_y <= 0.90
                )

                # Find white regions inside the black ring.
                inner_index = hierarchy[hole_index][2]

                while inner_index != -1:

                    inner = get_ellipse(contours[inner_index])

                    if inner is not None and hole_matches:

                        ix, iy, inner_major, inner_minor, inner_angle = inner

                        # The inner white circle should be
                        # about 16/30 of the outer diameter.
                        inner_ratio_x = inner_major / outer_major
                        inner_ratio_y = inner_minor / outer_minor

                        inner_matches = (
                            0.42 <= inner_ratio_x <= 0.65
                            and 0.42 <= inner_ratio_y <= 0.65
                        )

                        outer_error = np.hypot(
                            hx - ox,
                            hy - oy
                        )

                        inner_error = np.hypot(
                            ix - ox,
                            iy - oy
                        )

                        centres_match = (
                            outer_error < outer_major * 0.08
                            and inner_error < outer_major * 0.08
                        )

                        if inner_matches and centres_match:

                            # Convert coordinates back to
                            # the original camera resolution.
                            centre_x = ox / scale
                            centre_y = oy / scale

                            radius_major = outer_major / (2 * scale)
                            radius_minor = outer_minor / (2 * scale)
                            angle = outer_angle

                            # Rank candidates by how closely
                            # their three rings match the target.
                            score = (
                                abs(hole_ratio_x - 23 / 30)
                                + abs(hole_ratio_y - 23 / 30)
                                + abs(inner_ratio_x - 16 / 30)
                                + abs(inner_ratio_y - 16 / 30)
                            )

                            # Reject sudden jumps when tracking.
                            if previous is not None:
                                px, py, previous_radius, previous_minor, previous_angle = previous

                                distance = np.hypot(
                                    centre_x - px,
                                    centre_y - py
                                )

                                max_jump = max(
                                    18.0,
                                    min(h, w) * 0.05 / scale
                                )

                                if distance > max_jump:
                                    inner_index = hierarchy[inner_index][0]
                                    continue

                                previous_minor = max(previous_minor, 1.0)

                                major_ratio = radius_major / max(previous_radius, 1.0)
                                minor_ratio = radius_minor / previous_minor
                                angle_difference = abs(
                                    (angle - previous_angle + 90.0) % 180.0 - 90.0
                                )

                                if not (0.70 <= major_ratio <= 1.30):
                                    inner_index = hierarchy[inner_index][0]
                                    continue

                                if not (0.70 <= minor_ratio <= 1.30):
                                    inner_index = hierarchy[inner_index][0]
                                    continue

                                if angle_difference > 20.0:
                                    inner_index = hierarchy[inner_index][0]
                                    continue

                                score += 0.2 * distance / max_jump
                                score += 0.01 * angle_difference

                            candidates.append(
                                (
                                    score,
                                    -outer_area,
                                    (
                                        float(centre_x),
                                        float(centre_y),
                                        float(radius_major),
                                        float(radius_minor),
                                        float(angle)
                                    )
                                )
                            )

                    inner_index = hierarchy[inner_index][0]

            hole_index = hierarchy[hole_index][0]

    if not candidates:
        return None

    candidates.sort(key=lambda item: (item[0], item[1]))

    return candidates[0][2]

def find_marker(
    frame,
    detector,
    marker_id,
    clahe_fallback=False,
    upscale_fallback=False,
    adaptive_fallback=False
):
    """Find an ArUco marker using the original and fallback image passes."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    attempts = [(gray, 1.0)]

    # These adaptive-threshold passes were tested against the supplied
    # marker-4 screenshot and recovered ID 4 where grayscale did not.
    if adaptive_fallback:
        for block_size, constant in ((31, 7), (51, 9)):
            thresholded = cv2.adaptiveThreshold(
                gray,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                block_size,
                constant
            )
            attempts.append((thresholded, 1.0))

    if clahe_fallback:
        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )
        enhanced = clahe.apply(gray)
        attempts.append((enhanced, 1.0))

        if adaptive_fallback:
            enhanced_threshold = cv2.adaptiveThreshold(
                enhanced,
                255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                cv2.THRESH_BINARY,
                31,
                7
            )
            attempts.append((enhanced_threshold, 1.0))

    if upscale_fallback:
        source = attempts[-1][0]
        enlarged = cv2.resize(
            source,
            None,
            fx=1.5,
            fy=1.5,
            interpolation=cv2.INTER_CUBIC
        )
        attempts.append((enlarged, 1.5))

    last_corners = []
    last_ids = None

    for candidate_image, scale in attempts:
        
        corners, ids, rejected = detector.detectMarkers(candidate_image)
        last_corners = corners
        last_ids = ids

        if ids is None:
            continue

        matches = np.where(ids.flatten() == marker_id)[0]
        if len(matches) == 0:
            continue

        selected = corners[int(matches[0])].astype(np.float32) / scale
        centre = selected[0].mean(axis=0)

        return (
            (float(centre[0]), float(centre[1])),
            [selected],
            np.array([[marker_id]], dtype=np.int32)
        )

    return None, last_corners, last_ids


class Marker4TemplateWorker:
    """Asynchronous ID-specific fallback for a marker whose black border
    blends into a dark drone cover. It matches the known 4x4 data pattern,
    rather than depending only on the outside black square contour.
    """

    def __init__(self, dictionary, marker_id):
        full_marker = cv2.aruco.generateImageMarker(
            dictionary,
            marker_id,
            120,
            borderBits=1
        )
        # A 6x6 marker consists of a 1-cell black border and 4x4 data cells.
        self.inner_pattern = full_marker[20:100, 20:100]
        self.marker_id = marker_id
        self.frame_queue = queue.Queue(maxsize=1)
        self.stop_event = threading.Event()
        self.result_lock = threading.Lock()
        self.latest_result = None
        self.latest_result_frame = None
        self.latest_result_time = 0.0
        self.previous = None  # (centre_x, centre_y, side, angle), half-res units
        self.local_misses = 0
        self.last_full_scan = 0.0
        self.template_cache = {}
        self.thread = threading.Thread(
            target=self._run,
            name="marker4-template-worker",
            daemon=True
        )

    def start(self):
        self.thread.start()

    def submit(self, frame):
        """Queue only the newest frame; never block the camera loop."""
        try:
            self.frame_queue.put_nowait(frame.copy())
        except queue.Full:
            try:
                self.frame_queue.get_nowait()
                self.frame_queue.task_done()
            except queue.Empty:
                pass
            try:
                self.frame_queue.put_nowait(frame.copy())
            except queue.Full:
                pass

    def get_latest(self, max_age=0.60):
        """Return a new match together with the frame it came from."""
        with self.result_lock:
            age = time.monotonic() - self.latest_result_time
            if self.latest_result is None or age > max_age:
                return None
            packet = (
                self.latest_result,
                self.latest_result_frame,
                self.latest_result_time
            )
            # Consume each result only once; don't repeatedly reseed tracking.
            self.latest_result = None
            self.latest_result_frame = None
            return packet

    def stop(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=0.5)

    def _make_template(self, side, angle):
        side = int(side)
        angle = int(angle) % 360
        key = (side, angle)
        cached = self.template_cache.get(key)
        if cached is not None:
            return cached

        data_side = max(8, round(side * 4.0 / 6.0))
        pad = max(2, round(side * 0.08))
        data = cv2.resize(
            self.inner_pattern,
            (data_side, data_side),
            interpolation=cv2.INTER_AREA
        )

        canvas = np.zeros(
            (data_side + 2 * pad, data_side + 2 * pad),
            dtype=np.uint8
        )
        canvas[pad:pad + data_side, pad:pad + data_side] = data

        centre = (canvas.shape[1] / 2.0, canvas.shape[0] / 2.0)
        matrix = cv2.getRotationMatrix2D(centre, angle, 1.0)
        rotated = cv2.warpAffine(
            canvas,
            matrix,
            (canvas.shape[1], canvas.shape[0]),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=0
        )

        cached = (rotated, matrix)
        self.template_cache[key] = cached
        return cached

    def _search(self, gray, sizes, angles):
        best = None

        for side in sizes:
            if side < 18:
                continue

            for angle in angles:
                template, matrix = self._make_template(side, angle)
                if (template.shape[0] >= gray.shape[0]
                        or template.shape[1] >= gray.shape[1]):
                    continue

                response = cv2.matchTemplate(
                    gray,
                    template,
                    cv2.TM_CCOEFF_NORMED
                )
                _, score, _, location = cv2.minMaxLoc(response)

                if best is None or score > best[0]:
                    best = (
                        float(score),
                        int(side),
                        int(angle) % 360,
                        location,
                        template,
                        matrix
                    )

        return best

    def _package_result(self, frame_shape, match, origin_x, origin_y):
        score, side, angle, location, template, matrix = match
        patch_height, patch_width = template.shape[:2]
        patch_centre = np.array(
            [patch_width / 2.0, patch_height / 2.0],
            dtype=np.float32
        )

        centre_small = np.array(
            [location[0] + patch_centre[0] + origin_x,
             location[1] + patch_centre[1] + origin_y],
            dtype=np.float32
        )

        half_side = side / 2.0
        square = np.array(
            [[patch_centre[0] - half_side, patch_centre[1] - half_side],
             [patch_centre[0] + half_side, patch_centre[1] - half_side],
             [patch_centre[0] + half_side, patch_centre[1] + half_side],
             [patch_centre[0] - half_side, patch_centre[1] + half_side]],
            dtype=np.float32
        )

        rotated = cv2.transform(square.reshape(1, 4, 2), matrix)[0]
        rotated[:, 0] += location[0] + origin_x
        rotated[:, 1] += location[1] + origin_y

        # The matcher operates on a half-resolution image.
        full_centre = centre_small * 2.0
        full_corners = rotated * 2.0

        corners = np.array([full_corners], dtype=np.float32)
        ids = np.array([[self.marker_id]], dtype=np.int32)

        return (
            (float(full_centre[0]), float(full_centre[1])),
            [corners],
            ids,
            float(score),
            (float(full_centre[0] / 2.0),
             float(full_centre[1] / 2.0),
             float(side),
             float(angle))
        )

    def _full_search(self, gray, frame_shape):
        coarse = self._search(
            gray,
            range(18, 85, 6),
            range(0, 360, 30)
        )
        if coarse is None or coarse[0] < 0.40:
            return None

        _, side, angle, location, template, _ = coarse
        coarse_cx = location[0] + template.shape[1] / 2.0
        coarse_cy = location[1] + template.shape[0] / 2.0
        radius = int(max(side * 0.75 + 20, 36))

        x0 = max(0, int(coarse_cx - radius))
        y0 = max(0, int(coarse_cy - radius))
        x1 = min(gray.shape[1], int(coarse_cx + radius))
        y1 = min(gray.shape[0], int(coarse_cy + radius))
        roi = gray[y0:y1, x0:x1]

        fine = self._search(
            roi,
            range(max(18, side - 8), side + 9, 2),
            [(angle + delta) % 360 for delta in range(-30, 31, 5)]
        )
        if fine is None or fine[0] < 0.68:
            return None

        return self._package_result(frame_shape, fine, x0, y0)

    def _local_search(self, gray, frame_shape):
        if self.previous is None:
            return None

        previous_x, previous_y, previous_side, previous_angle = self.previous

        # A wider local window helps when the marker moves between worker frames.
        radius = int(max(previous_side * 2.0, 55))

        x0 = max(0, int(previous_x - radius))
        y0 = max(0, int(previous_y - radius))
        x1 = min(gray.shape[1], int(previous_x + radius))
        y1 = min(gray.shape[0], int(previous_y + radius))
        roi = gray[y0:y1, x0:x1]

        minimum_side = max(16, round(previous_side * 0.68))
        maximum_side = max(minimum_side + 2, round(previous_side * 1.32))

        local = self._search(
            roi,
            range(minimum_side, maximum_side + 1, 2),
            [(round(previous_angle + delta)) % 360
             for delta in range(-40, 41, 10)]
        )

        if local is None or local[0] < 0.62:
            return None

        return self._package_result(frame_shape, local, x0, y0)

    def _run(self):
        while not self.stop_event.is_set():
            try:
                frame = self.frame_queue.get(timeout=0.2)
            except queue.Empty:
                continue

            try:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                gray = cv2.resize(
                    gray,
                    None,
                    fx=0.5,
                    fy=0.5,
                    interpolation=cv2.INTER_AREA
                )

                result = None
                now = time.monotonic()

                if self.previous is not None:
                    result = self._local_search(gray, frame.shape)
                    if result is None:
                        self.local_misses += 1
                    else:
                        self.local_misses = 0

                should_full_scan = (
                    self.previous is None
                    or self.local_misses >= 1
                ) and (now - self.last_full_scan >= 0.45)

                if result is None and should_full_scan:
                    result = self._full_search(gray, frame.shape)
                    self.last_full_scan = now

                    if result is not None:
                        self.local_misses = 0
                    else:
                        self.previous = None
                        self.local_misses = 0

                if result is not None:
                    self.previous = result[4]

                with self.result_lock:
                    self.latest_result = result
                    self.latest_result_frame = frame if result is not None else None
                    self.latest_result_time = time.monotonic()

            except Exception as error:
                print(f"\nMarker 4 pattern fallback failed: {error}")
                with self.result_lock:
                    self.latest_result = None
                    self.latest_result_frame = None
                    self.latest_result_time = time.monotonic()
            finally:
                self.frame_queue.task_done()



class Marker4OpticalTracker:
    """Track marker-4 image features between decoded/template detections.

    This is a short-term visual track, not a fresh ArUco decode. The caller
    must label it as tracked/estimated and must not treat it as verified ID.
    """

    def __init__(self, marker_id):
        self.marker_id = marker_id
        self.previous_gray = None
        self.previous_points = None
        self.previous_corners = None
        self.misses = 0

    def clear(self):
        self.previous_gray = None
        self.previous_points = None
        self.previous_corners = None
        self.misses = 0

    @staticmethod
    def _small_gray(frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return cv2.resize(
            gray,
            None,
            fx=0.5,
            fy=0.5,
            interpolation=cv2.INTER_AREA
        )

    @staticmethod
    def _seed_points(gray, corners):
        quad = np.asarray(corners, dtype=np.float32).reshape(4, 2)
        centre = np.mean(quad, axis=0)
        # Focus feature selection on the inner marker pattern, not the
        # black outer border that can blend into the drone's black cover.
        inner_quad = centre + (quad - centre) * 0.72
        mask = np.zeros(gray.shape, dtype=np.uint8)
        cv2.fillConvexPoly(mask, np.round(inner_quad).astype(np.int32), 255)

        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=48,
            qualityLevel=0.004,
            minDistance=2.0,
            mask=mask,
            blockSize=3,
            useHarrisDetector=False
        )
        if points is None or len(points) < 4:
            return None
        return points.astype(np.float32)

    def reset(self, frame, corners):
        gray = self._small_gray(frame)
        quad = np.asarray(corners, dtype=np.float32).reshape(4, 2) * 0.5
        points = self._seed_points(gray, quad)
        if points is None or len(points) < 4:
            self.clear()
            return False

        self.previous_gray = gray
        self.previous_points = points
        self.previous_corners = quad
        self.misses = 0
        return True

    def update(self, frame):
        if (self.previous_gray is None or self.previous_points is None
                or self.previous_corners is None):
            return None

        gray = self._small_gray(frame)
        criteria = (
            cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
            30,
            0.01
        )
        lk_options = {
            "winSize": (31, 31),
            "maxLevel": 3,
            "criteria": criteria,
            "minEigThreshold": 1e-4
        }

        next_points, status_forward, error_forward = cv2.calcOpticalFlowPyrLK(
            self.previous_gray,
            gray,
            self.previous_points,
            None,
            **lk_options
        )

        if next_points is None or status_forward is None:
            self.misses += 1
            if self.misses >= 2:
                self.clear()
            return None

        back_points, status_backward, _ = cv2.calcOpticalFlowPyrLK(
            gray,
            self.previous_gray,
            next_points,
            None,
            **lk_options
        )

        if back_points is None or status_backward is None:
            self.misses += 1
            if self.misses >= 2:
                self.clear()
            return None

        old_xy = self.previous_points.reshape(-1, 2)
        new_xy = next_points.reshape(-1, 2)
        back_xy = back_points.reshape(-1, 2)
        forward_ok = status_forward.reshape(-1).astype(bool)
        backward_ok = status_backward.reshape(-1).astype(bool)
        fb_error = np.linalg.norm(old_xy - back_xy, axis=1)
        lk_error = error_forward.reshape(-1)

        good = (
            forward_ok
            & backward_ok
            & (fb_error < 1.8)
            & (lk_error < 45.0)
        )

        if int(np.count_nonzero(good)) < 4:
            self.misses += 1
            if self.misses >= 2:
                self.clear()
            return None

        old_good = old_xy[good]
        new_good = new_xy[good]
        homography, inlier_mask = cv2.findHomography(
            old_good,
            new_good,
            cv2.RANSAC,
            3.0
        )

        if homography is None or inlier_mask is None:
            self.misses += 1
            if self.misses >= 2:
                self.clear()
            return None

        inliers = inlier_mask.reshape(-1).astype(bool)
        inlier_count = int(np.count_nonzero(inliers))
        if inlier_count < 4 or inlier_count / len(old_good) < 0.60:
            self.misses += 1
            if self.misses >= 2:
                self.clear()
            return None

        transformed = cv2.perspectiveTransform(
            self.previous_corners.reshape(1, 4, 2),
            homography
        )[0]

        if not cv2.isContourConvex(np.round(transformed).astype(np.int32)):
            self.misses += 1
            if self.misses >= 2:
                self.clear()
            return None

        old_area = abs(cv2.contourArea(self.previous_corners.astype(np.float32)))
        new_area = abs(cv2.contourArea(transformed.astype(np.float32)))
        if old_area < 1.0 or not (0.45 <= new_area / old_area <= 2.2):
            self.misses += 1
            if self.misses >= 2:
                self.clear()
            return None

        centre = np.mean(transformed, axis=0)
        height, width = gray.shape
        if not (-20 <= centre[0] <= width + 20
                and -20 <= centre[1] <= height + 20):
            self.misses += 1
            if self.misses >= 2:
                self.clear()
            return None

        refreshed = self._seed_points(gray, transformed)
        if refreshed is None or len(refreshed) < 4:
            # Retain the inlier points if the new frame has weaker corners.
            refreshed = new_good[inliers].reshape(-1, 1, 2).astype(np.float32)

        self.previous_gray = gray
        self.previous_points = refreshed
        self.previous_corners = transformed.astype(np.float32)
        self.misses = 0

        full_corners = transformed * 2.0
        centre_full = centre * 2.0
        corners_list = [full_corners.reshape(1, 4, 2).astype(np.float32)]
        ids = np.array([[self.marker_id]], dtype=np.int32)

        return (
            (float(centre_full[0]), float(centre_full[1])),
            corners_list,
            ids
        )


def post_phone_status(url, payload, request_lock):
    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url.rstrip("/") + "/update",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request_lock:
        with urllib.request.urlopen(request, timeout=1.0) as response:
            response.read()


def phone_status_worker(url, payload_queue, stop_event, request_lock):
    """Send the newest camera payload without blocking camera processing."""
    last_warning = 0.0

    while not stop_event.is_set():
        try:
            payload = payload_queue.get(timeout=0.2)
        except queue.Empty:
            continue

        try:
            post_phone_status(url, payload, request_lock)
        except Exception as error:
            if time.monotonic() - last_warning > 5:
                print(f"\nPhone link unavailable ({error}); check ESP32 Wi-Fi connection")
                last_warning = time.monotonic()
        finally:
            payload_queue.task_done()

class FirebaseBridge:

    def __init__(self):
        self.id_token = None
        self.refresh_token = None
        self.token_time = 0
        self.sign_in()

    def sign_in(self):
        url = (
            "https://identitytoolkit.googleapis.com/v1/"
            "accounts:signUp?key=" + "AIzaSyAEUAkxcW0tHHqaMVsbI4ECE9XByblMqfo"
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
            + "AIzaSyAEUAkxcW0tHHqaMVsbI4ECE9XByblMqfo"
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
            "https://skydock-e289f-default-rtdb.asia-southeast1.firebasedatabase.app/".rstrip("/")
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

def get_esp32_status(esp32_url, request_lock):
    url = esp32_url.rstrip("/") + "/status"
    with request_lock:
        with urllib.request.urlopen(url, timeout=1.0) as response:
            return json.loads(response.read())

def firebase_upload_worker(esp32_url, firebase, stop_event, request_lock):
    last_warning = 0.0
    last_fb_upload = 0.0
    while not stop_event.is_set():
        try:
            esp_data = get_esp32_status(esp32_url, request_lock)
        except Exception as error:
            if time.monotonic() - last_warning > 5:
                print(f"\nESP32 status read failed: {error}")
                last_warning = time.monotonic()
            stop_event.wait(0.1)
            continue

        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with latest_local_lock:
            latest_local_data["distance_cm"] = esp_data.get("distance_cm")
            latest_local_data["switches"] = esp_data.get("switches", [])
            latest_local_data["updated_at"] = now_iso

        # Only upload to Firebase every 2 seconds so it never blocks local speed
        if time.monotonic() - last_fb_upload >= 2.0:
            try:
                firebase.upload({**esp_data, "updated_at": now_iso})
                last_fb_upload = time.monotonic()
            except Exception as error:
                if time.monotonic() - last_warning > 5:
                    print(f"\nFirebase upload failed: {error}")
                    last_warning = time.monotonic()

        stop_event.wait(0.05)
def describe_image_offset(dx, dy):
    if dx > 0:
        horizontal = f"{abs(dx):.0f} mm image-right"
    elif dx < 0:
        horizontal = f"{abs(dx):.0f} mm image-left"
    else:
        horizontal = "horizontally centred"

    if dy > 0:
        vertical = f"{abs(dy):.0f} mm image-down"
    elif dy < 0:
        vertical = f"{abs(dy):.0f} mm image-up"
    else:
        vertical = "vertically centred"

    return (
        f"Observed position: {horizontal}, {vertical}. "
        "Rough image estimate — HOLD."
)

def describe_offset_trend(history):
    """Describe how the observed offset magnitude changes over time."""
    if len(history) < 6:
        return "COLLECTING DATA"

    values = list(history)

    earlier = sum(values[:3]) / 3
    recent = sum(values[-3:]) / 3

    change = recent - earlier

    if change > 2.0:
        return "OBSERVED OFFSET INCREASING"
    elif change < -2.0:
        return "OBSERVED OFFSET DECREASING"
    else:
        return "OBSERVED OFFSET STABLE"
latest_local_data = {"vision": {}, "switches": [], "distance_cm": None}
latest_local_lock = threading.Lock()

class LocalDataHandler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/data":
            with latest_local_lock:
                body = json.dumps(latest_local_data).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Access-Control-Allow-Origin", "*")
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, format, *args):
        pass  # keep terminal clean

def start_local_server(port=8765):
    server = ThreadingHTTPServer(("0.0.0.0", port), LocalDataHandler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f"Fast local feed running at http://localhost:{port}/data")
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--down-camera", type=int, default=0,
                        help="Camera looking down at board (default: 1)")
    parser.add_argument("--up-camera", type=int, default=1,
                        help="Camera looking up at drone underside (default: 0)")
    parser.add_argument("--esp32", default="http://10.118.50.242",
                    help="ESP32 address")
    parser.add_argument("--top-id", type=int, default=TOP_MARKER_ID,
                        help="ArUco ID on top of drone")
    parser.add_argument("--bottom-id", type=int, default=BOTTOM_MARKER_ID,
                        help="ArUco ID on bottom of drone")
    args = parser.parse_args()
    print(f"ESP32 URL being used: {args.esp32}")
    print("Down camera:", args.down_camera)
    print("Up camera:", args.up_camera)
    start_local_server(8765)
    if not hasattr(cv2, "aruco"):
        raise RuntimeError("Install opencv-contrib-python; it includes cv2.aruco")
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(ARUCO_DICT)
    # Detector for marker 4 (down camera)
    top_params = aruco.DetectorParameters()
    top_params.adaptiveThreshWinSizeMin = 3
    top_params.adaptiveThreshWinSizeMax = 53
    top_params.adaptiveThreshWinSizeStep = 10
    top_params.minMarkerPerimeterRate = 0.008
    top_params.maxErroneousBitsInBorderRate = 0.45
    top_params.errorCorrectionRate = 0.75
    top_params.minOtsuStdDev = 3.0
    top_params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    top_params.cornerRefinementWinSize = 5
    top_params.cornerRefinementMaxIterations = 30
    top_params.cornerRefinementMinAccuracy = 0.1
    top_detector = aruco.ArucoDetector(dictionary, top_params)
    # Detector settings for marker 5 (sees smaller/farther markers)
    bottom_params = aruco.DetectorParameters()
    bottom_params.minMarkerPerimeterRate = 0.015
    bottom_params.polygonalApproxAccuracyRate = 0.05
    bottom_params.adaptiveThreshWinSizeMin = 3
    bottom_params.adaptiveThreshWinSizeMax = 23
    bottom_params.adaptiveThreshWinSizeStep = 10
    bottom_detector = aruco.ArucoDetector(dictionary, bottom_params)

    down = cv2.VideoCapture(args.down_camera, cv2.CAP_ANY)
    up = cv2.VideoCapture(args.up_camera, cv2.CAP_ANY)

    down.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    down.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    up.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    up.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    down.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    up.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    print("Down camera:",
      int(down.get(cv2.CAP_PROP_FRAME_WIDTH)),
      "x",
      int(down.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    print("Up camera:",
      int(up.get(cv2.CAP_PROP_FRAME_WIDTH)),
      "x",
      int(up.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    if not down.isOpened() or not up.isOpened():
        down.release()
        up.release()
        raise RuntimeError("Could not open both cameras; check camera indices and permissions")

    # Marker 4 fallback matches its internal 4x4 pattern on a dark cover.
    marker4_template_worker = Marker4TemplateWorker(
        dictionary, args.top_id
    )
    marker4_template_worker.start()
    marker4_optical_tracker = Marker4OpticalTracker(args.top_id)
    last_template_result_time = 0.0

    firebase = FirebaseBridge()
    firebase_stop = threading.Event()
    phone_status_stop = threading.Event()
    phone_status_queue = queue.Queue(maxsize=1)
    esp32_request_lock = threading.Lock()

    phone_thread = threading.Thread(
        target=phone_status_worker,
        args=(args.esp32, phone_status_queue, phone_status_stop, esp32_request_lock),
        daemon=True
    )
    phone_thread.start()

    firebase_thread = threading.Thread(
        target=firebase_upload_worker,
        args=(
            args.esp32,
            firebase,
            firebase_stop,
            esp32_request_lock
        ),
    daemon=True
    )
    firebase_thread.start()

    last_post = 0.0
    last_warning = 0.0
    last_marker4_template_submit = 0.0
    last_down_frame_time = None
    last_up_frame_time = None

    # Acquire the bullseye once for each camera setup/session.
    pad_history = deque(maxlen=5)
    offset_history = deque(maxlen=8)
    last_pad = None
    pad_locked = False

    try:
        while True:
            down_ok, down_frame = down.read()
            up_ok, up_frame = up.read()
            frame_time = time.monotonic()
            if down_ok:
                last_down_frame_time = frame_time
            if up_ok:
                last_up_frame_time = frame_time

            if "fps_start" not in locals():
                fps_start = time.time()
                fps_frames = 0

            fps_frames += 1
            elapsed = time.time() - fps_start

            if elapsed >= 2:
                fps = fps_frames / elapsed
                print(
                    f"\rProcessing speed: {fps:.1f} FPS     ",
                    end="",
                    flush=True
                )
                fps_start = time.time()
                fps_frames = 0

            if not down_ok or not up_ok:
                raise RuntimeError(
                    "One of the cameras stopped returning frames"
                )

            # First try a genuine ArUco decode on the current frame.
            top_detection_method = "ArUco"
            top, top_corners, top_ids = find_marker(
                down_frame,
                top_detector,
                args.top_id,
                clahe_fallback=True,
                upscale_fallback=False,
                adaptive_fallback=True
            )

            if top is not None:
                # A real decode refreshes the optical-flow reference.
                marker4_optical_tracker.reset(down_frame, top_corners)

            else:
                top_corners = []
                top_ids = None
                top_detection_method = "Searching for marker 4"

                # Track the marker's internal image features between frames.
                tracked = marker4_optical_tracker.update(down_frame)
                if tracked is not None:
                    top, top_corners, top_ids = tracked
                    top_detection_method = "Optical-flow track (not decoded)"
                else:
                    # Queue a fresh pattern search without blocking the camera loop.
                    marker_now = time.monotonic()
                    if marker_now - last_marker4_template_submit >= 0.12:
                        marker4_template_worker.submit(down_frame)
                        last_marker4_template_submit = marker_now

                    template_packet = marker4_template_worker.get_latest(
                        max_age=0.60
                    )

                    if template_packet is not None:
                        template_result, template_frame, result_time = template_packet

                        if (template_frame is not None
                                and result_time > last_template_result_time):
                            last_template_result_time = result_time
                            _, template_corners, _, template_score, _ = template_result

                            # Seed from the exact frame that produced the pattern match,
                            # then advance it to the current camera frame with optical flow.
                            if marker4_optical_tracker.reset(
                                template_frame,
                                template_corners
                            ):
                                tracked = marker4_optical_tracker.update(down_frame)
                            else:
                                tracked = None

                            if tracked is not None:
                                top, top_corners, top_ids = tracked
                                top_detection_method = (
                                    "ID 4 pattern + optical-flow track "
                                    f"(score {template_score:.2f}; not decoded)"
                                )
                            else:
                                top = None
                                top_corners = []
                                top_ids = None

            # Detect marker 5 in the up camera.
            bottom, bottom_corners, bottom_ids = find_marker(
                up_frame,
                bottom_detector,
                args.bottom_id
            )

            # Acquire the board reference during startup. Once locked,
            # keep using this fixed reference instead of re-detecting it
            # when a hand or the drone temporarily covers the bullseye.
            if not pad_locked:
                raw_pad = find_pad_bullseye(down_frame, last_pad)

                if raw_pad is not None:
                    pad_history.append(raw_pad)
                    samples = np.asarray(pad_history, dtype=np.float32)

                    # Median centre and ellipse radii. Treat ellipse angle as
                    # an undirected axis, so 0 and 180 degrees are equivalent.
                    median_x = float(np.median(samples[:, 0]))
                    median_y = float(np.median(samples[:, 1]))
                    median_major = float(np.median(samples[:, 2]))
                    median_minor = float(np.median(samples[:, 3]))

                    angle_radians = np.deg2rad(samples[:, 4] * 2.0)
                    mean_sin = float(np.mean(np.sin(angle_radians)))
                    mean_cos = float(np.mean(np.cos(angle_radians)))
                    median_angle = (
                        np.rad2deg(np.arctan2(mean_sin, mean_cos)) / 2.0
                    ) % 180.0

                    centre_errors = np.hypot(
                        samples[:, 0] - median_x,
                        samples[:, 1] - median_y
                    )
                    major_errors = np.abs(samples[:, 2] - median_major)
                    minor_errors = np.abs(samples[:, 3] - median_minor)
                    angle_errors = np.abs(
                        (samples[:, 4] - median_angle + 90.0) % 180.0 - 90.0
                    )

                    stable_centre = (
                        float(np.max(centre_errors))
                        <= max(10.0, median_major * 0.06)
                    )
                    stable_shape = (
                        float(np.max(major_errors)) <= max(8.0, median_major * 0.08)
                        and float(np.max(minor_errors)) <= max(8.0, median_minor * 0.08)
                        and float(np.max(angle_errors)) <= 8.0
                    )

                    last_pad = (
                        median_x,
                        median_y,
                        median_major,
                        median_minor,
                        float(median_angle)
                    )

                    if len(pad_history) == pad_history.maxlen and stable_centre and stable_shape:
                        pad_locked = True
                        print(
                            "\nBullseye ellipse reference locked for this session: "
                            f"x={last_pad[0]:.1f}, y={last_pad[1]:.1f}, "
                            f"radii=({last_pad[2]:.1f}, {last_pad[3]:.1f})px, "
                            f"angle={last_pad[4]:.1f}deg"
                        )

            # A locked reference remains valid while the camera and board
            # stay in the same positions, even if the target is obscured.
            pad = last_pad if pad_locked else None
            display_pad = last_pad

            # Draw marker 4 differently depending on whether its ID was
            # genuinely decoded or its position was only visually tracked.
            if top_ids is not None:
                if top_detection_method == "ArUco":
                    aruco.drawDetectedMarkers(
                        down_frame,
                        top_corners,
                        top_ids
                    )
                else:
                    for marker_quad in top_corners:
                        points = np.round(
                            np.asarray(marker_quad).reshape(4, 2)
                        ).astype(np.int32)
                        cv2.polylines(
                            down_frame,
                            [points],
                            True,
                            (255, 180, 0),
                            2
                        )

            if bottom_ids is not None:
                aruco.drawDetectedMarkers(
                    up_frame,
                    bottom_corners,
                    bottom_ids
                )

            # Draw the bullseye reference.
            if display_pad is not None:
                display_px, display_py, display_radius_major, display_radius_minor, display_angle = display_pad

                if pad_locked:
                    circle_colour = (0, 220, 255)  # Yellow: session reference locked.
                    reference_label = "PAD ELLIPSE REFERENCE LOCKED - KEEP CAMERA/BOARD STILL"
                else:
                    circle_colour = (0, 140, 255)  # Orange: candidate, not yet confirmed.
                    reference_label = "ACQUIRING BULLSEYE REFERENCE"

                # Draw all three expected ring boundaries as ellipses.
                # The ratios come from the physical board dimensions:
                # outer white 30 cm, black ring 23 cm, inner white 16 cm.
                ring_guides = (
                    (1.0, circle_colour),
                    (23.0 / 30.0, (255, 200, 0)),
                    (16.0 / 30.0, (0, 255, 100)),
                )

                for ring_scale, ring_colour in ring_guides:
                    axes = (
                        max(1, round(display_radius_major * ring_scale)),
                        max(1, round(display_radius_minor * ring_scale))
                    )

                    cv2.ellipse(
                        down_frame,
                        (round(display_px), round(display_py)),
                        axes,
                        float(display_angle),
                        0,
                        360,
                        ring_colour,
                        2
                    )

                # Mark the reference centre, not the sensor openings.
                cv2.drawMarker(
                    down_frame,
                    (round(display_px), round(display_py)),
                    circle_colour,
                    cv2.MARKER_CROSS,
                    18,
                    2
                )

                cv2.putText(
                    down_frame,
                    reference_label,
                    (12, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    circle_colour,
                    2
                )
            else:
                cv2.putText(
                    down_frame,
                    "SEARCHING FOR BULLSEYE - KEEP BOARD CLEAR",
                    (12, 55),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 140, 255),
                    2
                )

            # Work out whether both top marker and bullseye were detected.
            if top is None and pad is None:
                dx_mm = dy_mm = None
                top_text = (
                    "TOP: marker 4 and bullseye not detected"
                )

            elif top is None:
                dx_mm = dy_mm = None
                top_text = "TOP: marker 4 not detected"

            elif pad is None:
                dx_mm = dy_mm = None
                top_text = "TOP: waiting for bullseye reference lock"

            else:
                px, py, radius_major, radius_minor, pad_angle = pad

                # Retain a rough average image scale. This is not a
                # calibrated perspective transform or movement command.
                approximate_radius = (radius_major + radius_minor) / 2.0

                dx_px = top[0] - px
                dy_px = top[1] - py

                dx_mm = (
                    dx_px * PAD_DIAMETER_MM / (2 * approximate_radius)
                )

                dy_mm = (
                    dy_px * PAD_DIAMETER_MM / (2 * approximate_radius)
                )

                cv2.circle(
                    down_frame,
                    (round(top[0]), round(top[1])),
                    5,
                    (0, 255, 0),
                    -1
                )

                top_text = describe_image_offset(
                    dx_mm,
                    dy_mm
                )
                if top_detection_method != "ArUco":
                    top_text = "TRACKED ESTIMATE (not decoded): " + top_text

            # Display the bottom marker's image position.
            if bottom is not None:
                uh, uw = up_frame.shape[:2]
                ux, uy = uw / 2, uh / 2

                bottom_dx_px = bottom[0] - ux
                bottom_dy_px = bottom[1] - uy
                b_pts = bottom_corners[0][0]
                bottom_area = float(cv2.contourArea(b_pts))
                bottom_yaw_deg = float(
                    np.degrees(np.arctan2(
                        b_pts[1][1] - b_pts[0][1],
                        b_pts[1][0] - b_pts[0][0]
                    ))
                )

                cv2.drawMarker(
                    up_frame,
                    (round(ux), round(uy)),
                    (0, 220, 255),
                    cv2.MARKER_CROSS,
                    22,
                    2
                )

                cv2.circle(
                    up_frame,
                    (round(bottom[0]), round(bottom[1])),
                    5,
                    (0, 255, 0),
                    -1
                )

                bottom_text = (
                    f"BOTTOM marker {args.bottom_id}: image offset "
                    f"{bottom_dx_px:+.0f}, "
                    f"{bottom_dy_px:+.0f} px (uncalibrated)"
                )

            else:
                bottom_dx_px = bottom_dy_px = None
                bottom_area = bottom_yaw_deg = None
                bottom_text = (
                    f"BOTTOM: waiting for marker {args.bottom_id}"
                )

            # Display camera information.
            cv2.putText(
                down_frame,
                top_text,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (30, 255, 30),
                2
            )
            cv2.putText(
                down_frame,
                f"Marker 4: {top_detection_method}",
                (12, 82),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (255, 220, 80),
                1
            )

            cv2.putText(
                up_frame,
                bottom_text,
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (30, 255, 30),
                2
            )

            cv2.imshow(
                "Down camera: board and drone top",
                down_frame
            )

            cv2.imshow(
                "Up camera: drone underside",
                up_frame
            )
            offset_trend = "NO VALID MEASUREMENT"

            if dx_mm is not None and dy_mm is not None:
                offset_magnitude = float(np.hypot(dx_mm, dy_mm))
                offset_history.append(offset_magnitude)
                offset_trend = describe_offset_trend(offset_history)
            else:
                offset_history.clear()
            # Prepare data for the ESP32.
            payload = {
                "mode": "HOLD - CALIBRATION REQUIRED",
                "top": top_text,
                "bottom": bottom_text,
                "pad_found": pad_locked,
                "pad_reference_locked": pad_locked,
                "top_found": top is not None,
                "top_verified": top is not None and top_detection_method == "ArUco",
                "top_detection_method": top_detection_method,
                "bottom_found": bottom is not None,
                "top_frame_age": (None if last_down_frame_time is None else round(time.monotonic() - last_down_frame_time, 2)),
                "bottom_frame_age": (None if last_up_frame_time is None else round(time.monotonic() - last_up_frame_time, 2)),
                "offset_trend": offset_trend,
                "offset_magnitude_mm": (
                None if dx_mm is None or dy_mm is None
                else round(float(np.hypot(dx_mm, dy_mm)), 1)
                ),
                "top_offset_mm": (
                    None if dx_mm is None
                    else [round(dx_mm, 1), round(dy_mm, 1)]
                ),
                "bottom_offset_px": (
                    None if bottom_dx_px is None
                    else [
                        round(bottom_dx_px, 1),
                        round(bottom_dy_px, 1)
                    ]
                ),
                "bottom_marker_area": (
                    None if bottom_area is None else round(bottom_area, 1)
                ),
                "bottom_yaw_deg": (
                    None if bottom_yaw_deg is None else round(bottom_yaw_deg, 1)
                ),
                "warning": (
                    "Bullseye reference is locked for this session; "
                    "keep camera and board still. No descent or "
                    "pole-clearance guidance until calibrated."
                ),
            }

            with latest_local_lock:
                latest_local_data["vision"] = payload
                latest_local_data["updated_at"] = datetime.datetime.now(
                    datetime.timezone.utc
                ).isoformat()

            now = time.monotonic()

            if now - last_post >= 0.2:
                # Keep only the newest payload. The camera loop never waits
                # for Wi-Fi or an ESP32 HTTP timeout.
                try:
                    phone_status_queue.put_nowait(payload)
                except queue.Full:
                    try:
                        phone_status_queue.get_nowait()
                        phone_status_queue.task_done()
                    except queue.Empty:
                        pass

                    try:
                        phone_status_queue.put_nowait(payload)
                    except queue.Full:
                        pass

                last_post = now

            key = cv2.waitKey(1) & 0xFF

            if key == ord("r"):
                offset_history.clear()
                # Reacquire after repositioning the camera or board.
                pad_history.clear()
                last_pad = None
                pad_locked = False
                marker4_optical_tracker.clear()
                marker4_template_worker.previous = None
                marker4_template_worker.local_misses = 0
                print("\nBullseye and marker 4 references cleared. Keep the board and marker visible while reacquiring.")

            elif key in (ord("q"), 27):
                break
    finally:
        firebase_stop.set()
        phone_status_stop.set()
        marker4_template_worker.stop()
        down.release()
        up.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
