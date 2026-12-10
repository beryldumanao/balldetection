import cv2
import numpy as np
import argparse
import math
import time


# =====================================
# CONFIGURATION
# =====================================

MIN_CONTOUR_AREA = 1500

MIN_CIRCULARITY = 0.85 
MIN_RATIO = 0.60
MAX_RATIO = 1.50
MIN_EXTENT = 0.50
MAX_EXTENT = 0.88    
MIN_CIRCLE_FILL = 0.80 
MIN_SOLIDITY = 0.70
SPLIT_CORE_RATIO = 0.75 

RED_RANGES = [
    (np.array([0, 100, 70]), np.array([10, 255, 255])),
    (np.array([160, 100, 70]), np.array([179, 255, 255])),
]

# HSV biru
BLUE_RANGES = [
    (np.array([90, 100, 60]), np.array([130, 255, 255])),
]

OTHER_HUE_BANDS = [
    (11, 19),
    (20, 31),
    (32, 85),  
    (136, 159),  
]
OTHER_MIN_SAT = 50
OTHER_MIN_VAL = 90

WHITE_REQUIRES_REFERENCE = True  
WHITE_MIN_RADIUS = 20     
WHITE_MAX_RADIUS = 120
WHITE_HOUGH_PARAM2 = 28    
WHITE_MAX_SAT = 60        
WHITE_MIN_VAL = 140   

BALL_DIAMETER_CM = 6.0   
ASSUMED_HFOV_DEG = 60.0  

COLOR_RED = (0, 0, 255)
COLOR_BLUE = (255, 0, 0)
COLOR_OTHER = (0, 200, 255)

def parse_arguments():
    parser = argparse.ArgumentParser(description="Ball Color Detection")

    parser.add_argument(
        "--source",
        type=str,
        default="0",
        help="Camera index or video file"
    )

    parser.add_argument(
        "--diameter",
        type=float,
        default=BALL_DIAMETER_CM,
        help="Diameter asli bola dalam cm (default: %(default)s)"
    )

    parser.add_argument(
        "--focal",
        type=float,
        default=None,
        help="Focal length kamera dalam piksel (hasil kalibrasi). Default: perkiraan dari FOV"
    )

    parser.add_argument(
        "--debug",
        action="store_true",
        help="Tampilkan mask dan print alasan kontur ditolak"
    )

    return parser.parse_args()


# =====================================
# MASK HELPERS
# =====================================

def build_mask(hsv, ranges):
    mask = np.zeros(hsv.shape[:2], dtype=np.uint8)
    for lower, upper in ranges:
        mask |= cv2.inRange(hsv, lower, upper)
    return mask


def clean_mask(mask):
    kernel = np.ones((5, 5), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    return mask


# =====================================
# SPLIT TOUCHING BLOBS
# =====================================

def split_touching(mask):
    """
    Pisahkan bola berwarna sama yang menempel (jadi satu gumpalan di mask)
    dengan distance transform + watershed. Return daftar mask, satu per bola.
    """

    count, labels = cv2.connectedComponents(mask)

    parts = []

    for i in range(1, count):

        comp = (labels == i).astype(np.uint8) * 255

        if cv2.countNonZero(comp) < MIN_CONTOUR_AREA:
            continue

        dist = cv2.distanceTransform(comp, cv2.DIST_L2, 5)

        # Pusat bola = area yang jauh dari tepi. Bagian "leher" di antara
        # dua bola yang menempel jaraknya kecil sehingga terpisah di sini.
        _, core = cv2.threshold(dist, SPLIT_CORE_RATIO * dist.max(), 255, cv2.THRESH_BINARY)
        core = core.astype(np.uint8)

        n_cores, core_labels = cv2.connectedComponents(core)

        if n_cores <= 2:          # hanya satu bola
            parts.append(comp)
            continue

        # Tiap piksel gumpalan diberikan ke pusat bola terdekat
        seeds = np.where(core == 0, 255, 0).astype(np.uint8)
        _, nearest = cv2.distanceTransformWithLabels(
            seeds, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_CCOMP
        )

        for core_id in range(1, n_cores):
            label_here = nearest[core_labels == core_id][0]
            part = ((nearest == label_here) & (comp == 255)).astype(np.uint8) * 255
            parts.append(part)

    return parts


# =====================================
# BALL SHAPE FILTER
# =====================================

def check_contour(contour):
    """Return (lolos, alasan, nilai-nilai metrik)."""

    area = cv2.contourArea(contour)

    if area < MIN_CONTOUR_AREA:
        return False, "area kecil", None

    hull = cv2.convexHull(contour)
    hull_area = cv2.contourArea(hull)
    hull_perimeter = cv2.arcLength(hull, True)

    if hull_area == 0 or hull_perimeter == 0:
        return False, "hull kosong", None

    # Circularity dari HULL: cekungan akibat tertutup bola lain diabaikan
    circularity = (4 * np.pi * hull_area) / (hull_perimeter ** 2)

    x, y, w, h = cv2.boundingRect(contour)
    if h == 0:
        return False, "tinggi 0", None

    ratio = w / float(h)
    extent = area / float(w * h)
    solidity = area / hull_area

    # Seberapa penuh hull mengisi lingkaran pembungkus minimumnya.
    # Bola ~1.0, kotak hanya ~0.64.
    (_, _), radius = cv2.minEnclosingCircle(hull)
    circle_area = np.pi * radius * radius
    circle_fill = hull_area / circle_area if circle_area > 0 else 0

    metrics = (area, circularity, ratio, extent, solidity, circle_fill)

    if circularity < MIN_CIRCULARITY:
        return False, "circularity", metrics

    if not MIN_RATIO <= ratio <= MAX_RATIO:
        return False, "ratio", metrics

    if not MIN_EXTENT <= extent <= MAX_EXTENT:
        return False, "extent", metrics

    if circle_fill < MIN_CIRCLE_FILL:
        return False, "circle_fill", metrics

    if solidity < MIN_SOLIDITY:
        return False, "solidity", metrics

    return True, "ok", metrics


def find_ball_contours(mask, name="", debug=False):
    contours = []

    for part in split_touching(mask):
        found, _ = cv2.findContours(
            part,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )
        contours.extend(found)

    balls = []

    for contour in contours:

        ok, reason, m = check_contour(contour)

        if debug and m is not None:
            print(
                f"[{name:5s}] {reason:11s} "
                f"area={m[0]:.0f} circ={m[1]:.2f} "
                f"ratio={m[2]:.2f} extent={m[3]:.2f} solid={m[4]:.2f} fill={m[5]:.2f}"
            )

        if ok:
            balls.append(contour)

    return balls


# =====================================
# DRAW BALL
# =====================================

def draw_box(frame, x, y, w, h, label, color, sub_label=""):
    cv2.rectangle(frame, (x, y), (x + w, y + h), color, 3)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 2

    (tw, th), _ = cv2.getTextSize(label, font, scale, thickness)

    label_y = max(th + 14, y)

    cv2.rectangle(
        frame,
        (x, label_y - th - 14),
        (x + tw + 10, label_y),
        color,
        -1
    )

    cv2.putText(
        frame,
        label,
        (x + 5, label_y - 7),
        font,
        scale,
        (255, 255, 255),
        thickness,
        cv2.LINE_AA
    )

    # Jarak ditaruh di bawah kotak supaya tidak menabrak label bola di sebelahnya
    if sub_label:
        (sw, sh), _ = cv2.getTextSize(sub_label, font, scale, thickness)
        top = min(y + h, frame.shape[0] - sh - 14)

        cv2.rectangle(frame, (x, top), (x + sw + 10, top + sh + 12), color, -1)
        cv2.putText(
            frame,
            sub_label,
            (x + 5, top + sh + 4),
            font,
            scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA
        )


def draw_ball(frame, contour, label, color, sub_label=""):
    x, y, w, h = cv2.boundingRect(contour)
    draw_box(frame, x, y, w, h, label, color, sub_label)


# =====================================
# WHITE BALL (HoughCircles)
# =====================================

def overlaps(circle, others, factor=0.75):
    cx, cy, r = circle
    for ox, oy, orad in others:
        if math.hypot(cx - ox, cy - oy) < factor * (r + orad):
            return True
    return False


def find_white_balls(blurred, hsv, known_circles, debug=False):
    """Cari bola putih lewat lingkaran (Hough), lalu cek isinya putih/terang."""

    gray = cv2.cvtColor(blurred, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 5)

    if WHITE_REQUIRES_REFERENCE and not known_circles:
        return []

    # Kalau sudah ada bola berwarna, pakai ukurannya sebagai acuan
    if known_circles:
        r_med = float(np.median([c[2] for c in known_circles]))
        min_r = max(10, int(r_med * 0.6))
        max_r = int(r_med * 1.4)
    else:
        min_r, max_r = WHITE_MIN_RADIUS, WHITE_MAX_RADIUS

    circles = cv2.HoughCircles(
        gray,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=min_r * 1.5,
        param1=100,
        param2=WHITE_HOUGH_PARAM2,
        minRadius=min_r,
        maxRadius=max_r
    )

    found = []

    if circles is None:
        return found

    for cx, cy, r in circles[0]:

        candidate = (float(cx), float(cy), float(r))

        # Lewati lingkaran yang menimpa bola berwarna / putih yang sudah ada
        if overlaps(candidate, known_circles + found):
            continue

        # Ukur warna di bagian dalam lingkaran
        inner = np.zeros(gray.shape, dtype=np.uint8)
        cv2.circle(inner, (int(cx), int(cy)), int(r * 0.7), 255, -1)
        _, mean_s, mean_v, _ = cv2.mean(hsv, mask=inner)

        ok = mean_s <= WHITE_MAX_SAT and mean_v >= WHITE_MIN_VAL

        if debug:
            print(
                f"[white] {'ok' if ok else 'reject':6s} "
                f"r={r:.0f} sat={mean_s:.0f} val={mean_v:.0f}"
            )

        if ok:
            found.append(candidate)

    return found


# =====================================
# DISTANCE
# =====================================

def estimate_distance_cm(diameter_px, diameter_cm, focal_px):
    if diameter_px <= 0:
        return None
    return diameter_cm * focal_px / diameter_px


def format_distance(distance_cm):
    if distance_cm is None:
        return ""
    if distance_cm >= 100:
        return f"{distance_cm / 100:.2f} m"
    return f"{distance_cm:.1f} cm"


# =====================================
# FPS OVERLAY
# =====================================

def draw_fps(frame, fps):
    text = f"FPS: {fps:.1f}"
    font = cv2.FONT_HERSHEY_SIMPLEX
    pos = (10, 28)

    # Garis tepi hitam supaya terbaca di latar apa pun
    cv2.putText(frame, text, pos, font, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(frame, text, pos, font, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


# =====================================
# BALL COLOR DETECTION
# =====================================

def detect_ball(frame, debug=False, diameter_cm=BALL_DIAMETER_CM, focal_px=None):

    # Focal length: dari kalibrasi (--focal), atau perkiraan dari FOV horizontal
    if focal_px is None:
        focal_px = (frame.shape[1] / 2) / math.tan(math.radians(ASSUMED_HFOV_DEG / 2))

    blurred = cv2.GaussianBlur(frame, (7, 7), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

    # ---------------------------------
    # MASKS PER WARNA
    # ---------------------------------

    red_mask = build_mask(hsv, RED_RANGES)
    blue_mask = build_mask(hsv, BLUE_RANGES)

    # ---------------------------------
    # OTHER MASKS: satu mask per pita hue
    # ---------------------------------

    other_masks = []

    for h_low, h_high in OTHER_HUE_BANDS:
        band = cv2.inRange(
            hsv,
            np.array([h_low, OTHER_MIN_SAT, OTHER_MIN_VAL]),
            np.array([h_high, 255, 255])
        )
        other_masks.append(clean_mask(band))

    # ---------------------------------
    # CLEAN
    # ---------------------------------

    red_mask = clean_mask(red_mask)
    blue_mask = clean_mask(blue_mask)

    # ---------------------------------
    # FIND + DRAW
    # ---------------------------------

    groups = [
        ("red", red_mask, "RED BALL", COLOR_RED),
        ("blue", blue_mask, "BLUE BALL", COLOR_BLUE),
    ]

    for i, band_mask in enumerate(other_masks):
        groups.append((f"oth{i}", band_mask, "OTHER BALL", COLOR_OTHER))

    candidates = []

    for name, mask, label, color in groups:
        for contour in find_ball_contours(mask, name, debug):
            (cx, cy), radius = cv2.minEnclosingCircle(cv2.convexHull(contour))
            candidates.append((radius, cx, cy, contour, label, color))

    # Buang duplikat (bola yang sama muncul di dua pita hue): yang terbesar menang
    candidates.sort(key=lambda c: -c[0])

    known_circles = []

    for radius, cx, cy, contour, label, color in candidates:

        duplicate = any(
            math.hypot(cx - kx, cy - ky) < 0.6 * max(radius, kr)
            for kx, ky, kr in known_circles
        )

        if duplicate:
            continue

        # Diameter dari lingkaran pembungkus hull: tetap wajar untuk bola yang
        # sebagian tertutup bola lain (bounding box akan terlalu kecil).
        distance = estimate_distance_cm(2 * radius, diameter_cm, focal_px)
        draw_ball(frame, contour, label, color, format_distance(distance))
        known_circles.append((cx, cy, radius))

    # Bola putih: dicari terakhir, setelah semua bola berwarna diketahui
    for cx, cy, r in find_white_balls(blurred, hsv, known_circles, debug):
        distance = estimate_distance_cm(2 * r, diameter_cm, focal_px)
        draw_box(
            frame,
            int(cx - r), int(cy - r), int(2 * r), int(2 * r),
            "OTHER BALL", COLOR_OTHER, format_distance(distance)
        )

    if debug:
        cv2.imshow("mask red", red_mask)
        cv2.imshow("mask blue", blue_mask)
        combined = np.zeros_like(red_mask)
        for m in other_masks:
            combined |= m
        cv2.imshow("mask other", combined)

    return frame


# =====================================
# MAIN PROGRAM
# =====================================

def main():

    args = parse_arguments()

    source = int(args.source) if args.source.isdigit() else args.source

    camera = cv2.VideoCapture(source)

    if not camera.isOpened():
        print("[ERROR] Cannot open source!")
        print(f"[INFO] Source: {args.source}")
        return

    print("================================")
    print("       BALL COLOR DETECTION")
    print("================================")
    print(f"Source: {args.source}")
    print("Detection: ACTIVE")
    print(f"Ball diameter: {args.diameter} cm")
    print("Press Q to exit, D to toggle debug")
    print("================================")

    debug = args.debug

    fps = 0.0
    prev_time = time.perf_counter()

    try:

        while True:

            success, frame = camera.read()

            if not success:
                print("[ERROR] Failed to read frame!")
                break

            result = detect_ball(frame, debug, args.diameter, args.focal)

            # FPS (dihaluskan supaya angkanya tidak loncat-loncat)
            now = time.perf_counter()
            dt = now - prev_time
            prev_time = now
            if dt > 0:
                inst_fps = 1.0 / dt
                fps = inst_fps if fps == 0 else 0.9 * fps + 0.1 * inst_fps

            draw_fps(result, fps)

            cv2.imshow("Ball Color Detection", result)

            key = cv2.waitKey(1) & 0xFF

            if key == ord("q"):
                break

            if key == ord("d"):
                debug = not debug
                if not debug:
                    for w in ("red", "blue", "other"):
                        cv2.destroyWindow(f"mask {w}")

    finally:
        camera.release()
        cv2.destroyAllWindows()


# =====================================
# EXECUTION
# =====================================

if __name__ == "__main__":
    main()