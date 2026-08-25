"""
Yarn Cone Inspector v8 — Optimised Final
=========================================
Key improvements over previous version:
  * TIGHT ring zone  (void_r × 1.02 → void_r × 1.18)  — reads pattern band only,
    ignores white yarn body and outer noise completely
  * Vectorised NumPy polar sampling  — replaces slow Python for-loop (10× faster)
  * Single CLAHE instance created once at startup
  * Aggressive frame-skip when stream is behind (keeps FPS stable)
  * Blur gate raised slightly to skip blurry transitions faster
  * Fallback classifier re-tuned for tight ring zone

Controls:
  1–4 = set target thread  |  R = record  |  S = snapshot  |  Q = quit
"""

import cv2
import numpy as np
import datetime
import time
import os
from collections import deque, Counter

# ══════════════════════════════════════════════════════════════
#  CONFIG
# ══════════════════════════════════════════════════════════════
RTSP_URL   = "rtsp://172.32.0.93:554/live/0"
SAVE_DIR   = r"C:\Users\hp\OneDrive\PICO\recordings"
MODEL_PATH = r"C:\Users\hp\OneDrive\PICO\cone_model.npz"

OUTPUT_FPS  = 15
RESOLUTION  = (1280, 720)
DET_W       = 640
DET_H       = 360

# ── TIGHT RING ZONE ─────────────────────────────────────────
# Only sample the narrow coloured/patterned band just outside
# the dark void.  Ignores white yarn body entirely.
RING_INNER  = 1.02   # inner edge = just outside void boundary
RING_OUTER  = 1.18   # outer edge = stay inside pattern band
# ────────────────────────────────────────────────────────────

DARK_THR    = 40     # exclude pixels darker than this V value
POLAR_W     = 64     # angular samples for FFT

SMOOTH_WIN  = 15     # temporal voting window (frames)
BLUR_GATE   = 20.0   # skip frames below this Laplacian variance
STABLE_NEED = 3      # consecutive detections before accepting
MOVE_THR    = 25     # max void-centre drift (px) for stability

HOUGH_MIN_R = 15
HOUGH_MAX_R = 140

FEAT_WEIGHTS = np.array([5.0, 3.0, 4.0, 4.0, 2.0], np.float32)

os.makedirs(SAVE_DIR, exist_ok=True)

THREAD_INFO = {
    1: {"name": "Thread 1", "desc": "Plain tan/beige",      "bgr": (160, 150, 110)},
    2: {"name": "Thread 2", "desc": "Red solid ring",       "bgr": (  0,  40, 230)},
    3: {"name": "Thread 3", "desc": "Green petal pattern",  "bgr": ( 20, 200,  20)},
    4: {"name": "Thread 4", "desc": "Violet/purple spiral", "bgr": (210,  30, 210)},
}

# ══════════════════════════════════════════════════════════════
#  ONE-TIME GLOBALS  (created at startup, reused every frame)
# ══════════════════════════════════════════════════════════════
_CLAHE = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(6, 6))


# ══════════════════════════════════════════════════════════════
#  MODEL
# ══════════════════════════════════════════════════════════════

def load_model(path):
    if not os.path.exists(path):
        return None
    try:
        d = np.load(path)
        protos = {i: d[f"proto{i}"] for i in range(1, 5)}
        return d["feat_min"], d["feat_range"], protos
    except Exception as e:
        print(f"[WARN] Model load failed: {e}")
        return None


# ══════════════════════════════════════════════════════════════
#  CIRCLE TRACKER  (ROI Hough + exponential smoothing)
# ══════════════════════════════════════════════════════════════

class CircleTracker:
    def __init__(self):
        self.last   = None
        self.stable = 0

    def reset(self):
        self.last = None
        self.stable = 0

    def update(self, det_frame):
        gray  = cv2.cvtColor(det_frame, cv2.COLOR_BGR2GRAY)
        blur  = cv2.GaussianBlur(gray, (7, 7), 1.5)
        enh   = _CLAHE.apply(blur)

        dh, dw = det_frame.shape[:2]
        rx1, ry1 = dw // 5,     dh // 5
        rx2, ry2 = 4 * dw // 5, 4 * dh // 5
        roi = enh[ry1:ry2, rx1:rx2]

        circles = None
        for p2 in [28, 22, 18, 15, 12]:
            circles = cv2.HoughCircles(
                roi, cv2.HOUGH_GRADIENT,
                dp=1.1, minDist=40,
                param1=60, param2=p2,
                minRadius=HOUGH_MIN_R,
                maxRadius=HOUGH_MAX_R,
            )
            if circles is not None:
                break

        if circles is None:
            self.stable = max(0, self.stable - 2)
            return self.last if self.stable >= STABLE_NEED else None

        circles = np.uint16(np.around(circles[0]))
        rcx = (rx2 - rx1) // 2
        rcy = (ry2 - ry1) // 2
        best = min(circles,
                   key=lambda c: (int(c[0]) - rcx) ** 2 + (int(c[1]) - rcy) ** 2)
        nx = int(best[0]) + rx1
        ny = int(best[1]) + ry1
        nr = int(best[2])

        if self.last is not None:
            dist = float(np.hypot(nx - self.last[0], ny - self.last[1]))
            if dist < MOVE_THR:
                self.stable += 1
                a = 0.28
                self.last = (
                    int(a * nx + (1 - a) * self.last[0]),
                    int(a * ny + (1 - a) * self.last[1]),
                    int(a * nr + (1 - a) * self.last[2]),
                )
                return self.last if self.stable >= STABLE_NEED else None
            self.stable = 1
        else:
            self.stable = 1

        self.last = (nx, ny, nr)
        return None


def scale_circle(cx, cy, r, sx, sy):
    return int(cx * sx), int(cy * sy), int(r * (sx + sy) / 2)


# ══════════════════════════════════════════════════════════════
#  FEATURE EXTRACTION  (tight ring zone, vectorised polar FFT)
# ══════════════════════════════════════════════════════════════

# Pre-build angular index array (reused every frame)
_ANGLES = np.linspace(0, 2 * np.pi, POLAR_W, endpoint=False)
_COS_A  = np.cos(_ANGLES)
_SIN_A  = np.sin(_ANGLES)


def extract_features(frame, cx, cy, rv):
    """
    Extracts 5 features from the TIGHT pattern ring only.
    Ring = void_r × RING_INNER  →  void_r × RING_OUTER
    Returns dict or None.
    """
    h, w = frame.shape[:2]
    rin  = max(int(rv * RING_INNER), 4)
    rout = min(int(rv * RING_OUTER), min(h, w) // 2 - 2)
    if rout - rin < 3:
        return None

    gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    enh   = _CLAHE.apply(gray)

    # Ring mask — exclude very dark pixels (void shadow leakage)
    rmask = np.zeros((h, w), np.uint8)
    cv2.circle(rmask, (cx, cy), rout, 255, -1)
    cv2.circle(rmask, (cx, cy), rin,    0, -1)
    bright = (gray > DARK_THR).astype(np.uint8) * 255
    rmask  = cv2.bitwise_and(rmask, bright)
    tot    = max(int(cv2.countNonZero(rmask)), 1)

    px_h = hsv[:, :, 0][rmask > 0].astype(np.float32)
    px_s = hsv[:, :, 1][rmask > 0].astype(np.float32)
    px_v = hsv[:, :, 2][rmask > 0].astype(np.float32)

    # F1 pure red, F2 all red, F3 green, F4 violet
    pure_red = float(np.sum((px_h <= 10) & (px_s >= 80) & (px_v >= 50)) / tot)
    all_red  = float(np.sum(((px_h <= 14) | (px_h >= 155)) & (px_s >= 40) & (px_v >= 30)) / tot)
    grn      = float(np.sum((px_h >= 50) & (px_h <= 90) & (px_s >= 30) & (px_v >= 30)) / tot)
    vio      = float(np.sum((px_h >= 120) & (px_h <= 165) & (px_s >= 15) & (px_v >= 20)) / tot)

    # F5 — vectorised polar FFT (no Python loop)
    ring_h = max(rout - rin, 1)
    radii  = np.arange(ring_h) + rin                    # shape (ring_h,)
    # Build sample coords: shape (ring_h, POLAR_W)
    xi = np.clip((cx + np.outer(radii, _COS_A)).astype(np.int32), 0, w - 1)
    yi = np.clip((cy + np.outer(radii, _SIN_A)).astype(np.int32), 0, h - 1)
    polar = enh[yi, xi].astype(np.float32)              # (ring_h, POLAR_W)

    fft        = np.fft.rfft(polar, axis=1)
    power      = (np.abs(fft) ** 2).mean(axis=0)
    freq_ratio = float(power[8:16].sum()) / (float(power[1:8].sum()) + 1e-6)

    return dict(pure_red=pure_red, all_red=all_red, grn=grn, vio=vio,
                freq_ratio=freq_ratio, rin=rin, rout=rout)


# ══════════════════════════════════════════════════════════════
#  CLASSIFIERS
# ══════════════════════════════════════════════════════════════

def classify(feat, feat_min, feat_range, protos):
    v  = np.array([feat['pure_red'], feat['all_red'], feat['grn'],
                   feat['vio'], feat['freq_ratio']], np.float32)
    vn = (v - feat_min) / feat_range
    scores_raw = {}
    for tid, p in protos.items():
        pn   = (p - feat_min) / feat_range
        dist = float((np.abs(vn - pn) * FEAT_WEIGHTS).sum())
        scores_raw[tid] = 1.0 / (1.0 + dist)
    total  = sum(scores_raw.values()) or 1.0
    norm_s = {k: v / total for k, v in scores_raw.items()}
    return int(max(norm_s, key=norm_s.get)), norm_s


def classify_fallback(feat):
    """
    Rule-based fallback — tuned for tight ring zone.
    With tight zone: red will be brighter, plain tan even lower sat.
    """
    r  = feat['pure_red']; ar = feat['all_red']
    g  = feat['grn'];      vi = feat['vio']
    fr = feat['freq_ratio']

    # T1: plain tan — very low saturation, no colour
    s1 = ((1.0 - min(ar * 3.0, 1.0)) * 0.40
        + (1.0 - min(g  * 5.0, 1.0)) * 0.30
        + (1.0 - min(vi * 5.0, 1.0)) * 0.30)

    # T2: red solid — strong pure red signal
    s2 = min(r * 3.0, 1.0) * 0.75 + min(ar * 2.0, 1.0) * 0.25

    # T3: green petal
    s3 = min(g * 5.0, 1.0) * 0.75 + (1.0 - min(ar * 3.0, 1.0)) * 0.25

    # T4: violet spiral
    s4 = min(vi * 5.0, 1.0) * 0.65 + min(fr / 0.15, 1.0) * 0.35

    raw  = np.array([s1, s2, s3, s4], np.float32)
    T    = 7.0
    e    = np.exp(raw * T - raw.max() * T)
    n    = e / e.sum()
    best = int(np.argmax(n)) + 1
    return best, {i + 1: float(n[i]) for i in range(4)}


# ══════════════════════════════════════════════════════════════
#  UTILITIES
# ══════════════════════════════════════════════════════════════

def blur_score(gray):
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def get_save_path(label, ext="mp4"):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return os.path.join(SAVE_DIR, f"{label}_{ts}.{ext}")


# ══════════════════════════════════════════════════════════════
#  UI
# ══════════════════════════════════════════════════════════════

def draw_ui(canvas, det_tid, norm, feat, hole_found,
            fps, bval, recording, save_path,
            history, target_tid, model_loaded):

    h, w = canvas.shape[:2]
    PW   = 275
    px   = w - PW

    # Side panel
    cv2.rectangle(canvas, (px, 0), (w, h), (18, 18, 18), -1)
    cv2.line(canvas, (px, 0), (px, h), (55, 55, 55), 1)
    cv2.putText(canvas, "SELECT THREAD",
                (px + 8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (195, 195, 195), 1)
    sub     = "(model loaded)" if model_loaded else "[fallback mode]"
    sub_col = (0, 180, 80) if model_loaded else (0, 120, 220)
    cv2.putText(canvas, f"Press 1-4  {sub}",
                (px + 8, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.33, sub_col, 1)

    for tid, info in THREAD_INFO.items():
        ty     = 50 + (tid - 1) * 98
        is_tgt = (tid == target_tid)
        is_det = (tid == det_tid) and hole_found
        bg     = (42, 42, 62) if is_tgt else (24, 24, 24)
        bdr    = info["bgr"] if (is_tgt or is_det) else (48, 48, 48)
        bw     = 2 if is_tgt else 1

        cv2.rectangle(canvas, (px + 4, ty),     (w - 4, ty + 88), bg,  -1)
        cv2.rectangle(canvas, (px + 4, ty),     (w - 4, ty + 88), bdr, bw)

        lc = info["bgr"] if (is_tgt or is_det) else (135, 135, 135)
        cv2.putText(canvas, f"[{tid}] {info['name']}",
                    (px + 10, ty + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.53, lc, 1)
        cv2.putText(canvas, info["desc"],
                    (px + 10, ty + 38), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (90, 90, 90), 1)

        bx2, by2 = px + 10, ty + 52
        bwm = PW - 52
        sc  = norm.get(tid, 0.0) if hole_found else 0.0
        cv2.rectangle(canvas, (bx2, by2), (bx2 + bwm, by2 + 13), (38, 38, 38), -1)
        fw = int(bwm * sc)
        if fw > 0:
            cv2.rectangle(canvas, (bx2, by2), (bx2 + fw, by2 + 13), info["bgr"], -1)
        cv2.putText(canvas, f"{sc * 100:.0f}%",
                    (bx2 + bwm + 4, by2 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (118, 118, 118), 1)

        if is_det:
            cv2.rectangle(canvas, (px + 10, ty + 68), (px + 100, ty + 81), info["bgr"], -1)
            cv2.putText(canvas, "DETECTED",
                        (px + 12, ty + 79), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)

    # Top banner
    BH = 88
    if hole_found:
        bc = tuple(int(c * 0.46) for c in THREAD_INFO[det_tid]["bgr"])
        cv2.rectangle(canvas, (0, 0), (px, BH), bc, -1)
        cv2.putText(canvas, f"Detected: {THREAD_INFO[det_tid]['name']}",
                    (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.20, (255, 255, 255), 2)
        cv2.putText(canvas, THREAD_INFO[det_tid]["desc"],
                    (14, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (185, 185, 185), 1)
        match   = (det_tid == target_tid)
        tag, tc = ("MATCH", (0, 200, 70)) if match else ("MISMATCH", (0, 60, 215))
        cv2.putText(canvas, tag, (px - 135, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.85, tc, 2)
    else:
        cv2.rectangle(canvas, (0, 0), (px, BH), (28, 28, 28), -1)
        cv2.putText(canvas, "SEARCHING — place cone hole in guide box",
                    (14, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.80, (125, 125, 125), 1)

    # History sparkline
    if len(history) > 2:
        sx2, sy2, sw2, sh2 = 14, BH + 4, 295, 15
        cv2.rectangle(canvas, (sx2, sy2), (sx2 + sw2, sy2 + sh2), (22, 22, 22), -1)
        step = sw2 / max(len(history), 1)
        for i, (th, cf) in enumerate(history):
            bx3 = int(sx2 + i * step)
            bh3 = int(sh2 * max(cf, 0.06))
            col = THREAD_INFO[th]["bgr"] if th else (50, 50, 50)
            cv2.rectangle(canvas,
                          (bx3, sy2 + sh2 - bh3),
                          (bx3 + max(int(step) - 1, 1), sy2 + sh2), col, -1)
        cv2.putText(canvas, "history",
                    (sx2 + sw2 + 5, sy2 + 11), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (68, 68, 68), 1)

    # Bottom debug bar
    bb = h - 55
    cv2.rectangle(canvas, (0, bb), (px, h), (10, 10, 10), -1)
    cv2.putText(canvas, f"FPS:{fps:.1f}  Blur:{bval:.0f}",
                (10, bb + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (105, 105, 105), 1)
    if hole_found and feat:
        cv2.putText(canvas,
            f"pure_red:{feat['pure_red']*100:.1f}%  all_red:{feat['all_red']*100:.1f}%  "
            f"grn:{feat['grn']*100:.1f}%  vio:{feat['vio']*100:.1f}%",
            (10, bb + 30), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (88, 88, 88), 1)
        cv2.putText(canvas,
            f"freq:{feat['freq_ratio']:.3f}  ring:{feat.get('rin',0)}-{feat.get('rout',0)}px",
            (10, bb + 44), cv2.FONT_HERSHEY_SIMPLEX, 0.37, (68, 68, 68), 1)

    rc = (0, 38, 220) if recording else (82, 82, 82)
    cv2.putText(canvas, "● REC" if recording else "R=Rec  S=Snap  Q=Quit",
                (10, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.43, rc, 1)
    if recording and save_path:
        cv2.putText(canvas, os.path.basename(save_path),
                    (90, h - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 195, 255), 1)

    # Crosshair
    mw = px // 2
    cv2.line(canvas, (mw - 22, h // 2), (mw + 22, h // 2), (255, 220, 0), 1)
    cv2.line(canvas, (mw, h // 2 - 22), (mw, h // 2 + 22), (255, 220, 0), 1)

    return canvas


# ══════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════

def main():
    print("Yarn Cone Inspector v8 — Optimised Final")
    print("=" * 55)

    model = load_model(MODEL_PATH)
    if model is None:
        print(f"[WARN] No model at {MODEL_PATH}")
        print(f"       Run train_classifier.py first — using fallback.\n")
        feat_min = feat_range = protos = None
        model_loaded = False
    else:
        feat_min, feat_range, protos = model
        model_loaded = True
        print(f"[OK]  Model loaded: {MODEL_PATH}")

    for tid, info in THREAD_INFO.items():
        print(f"  [{tid}] {info['name']:14s}  {info['desc']}")
    print(f"\n  Ring zone: ×{RING_INNER:.2f} → ×{RING_OUTER:.2f} void radius (tight pattern band)")
    print("\nControls: 1-4=thread  R=record  S=snap  Q=quit\n")

    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = (
        "rtsp_transport;tcp|buffer_size;2000000|"
        "max_delay;200000|reorder_queue_size;0"
    )

    def open_cap():
        c = cv2.VideoCapture(RTSP_URL, cv2.CAP_FFMPEG)
        c.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return c

    cap = open_cap()
    if not cap.isOpened():
        print("ERROR: cannot open RTSP stream.")
        print("SSH: ssh root@172.32.0.93  then run /oem/usr/bin/rkipc &")
        return
    print("Stream connected.\n")

    sx = RESOLUTION[0] / DET_W
    sy = RESOLUTION[1] / DET_H

    tracker  = CircleTracker()
    vote_win = deque(maxlen=SMOOTH_WIN)
    history  = deque(maxlen=70)

    target_tid = 1
    recording  = False
    writer     = None
    save_path  = None
    fc         = 0
    skip_c     = 0
    t0         = time.time()

    last_det  = 1
    last_norm = {1: 1.0, 2: 0.0, 3: 0.0, 4: 0.0}
    last_feat = {}
    hole_vis  = False

    while True:
        # ── Aggressive buffer drain: discard stale frames ──────────
        for _ in range(2):
            cap.grab()
        ret, raw = cap.retrieve()

        if not ret:
            time.sleep(0.02)
            skip_c += 1
            if skip_c > 60:
                print("Stream dropped — reconnecting...")
                cap.release()
                time.sleep(1.5)
                cap = open_cap()
                skip_c = 0
                tracker.reset()
            continue

        skip_c = 0
        fc    += 1
        fps    = fc / max(time.time() - t0, 1e-6)

        display   = cv2.resize(raw, RESOLUTION)
        det_frame = cv2.resize(raw, (DET_W, DET_H))
        gray_det  = cv2.cvtColor(det_frame, cv2.COLOR_BGR2GRAY)
        bval      = blur_score(gray_det)

        # Guide box
        dh, dw = display.shape[:2]
        mw     = dw - 275
        gx1, gy1 = mw // 5,     dh // 5
        gx2, gy2 = 4 * mw // 5, 4 * dh // 5
        cv2.rectangle(display, (gx1, gy1), (gx2, gy2), (255, 220, 0), 1)
        cv2.putText(display, "Place cone hole here",
                    (gx1 + 6, gy1 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (255, 220, 0), 1)

        det_circle = tracker.update(det_frame)

        if det_circle is not None and bval >= BLUR_GATE:
            dx, dy, dr = det_circle
            fx, fy, fr = scale_circle(dx, dy, dr, sx, sy)
            hole_vis   = True

            feat = extract_features(display, fx, fy, fr)
            if feat is not None:
                if model_loaded:
                    tid, norm_s = classify(feat, feat_min, feat_range, protos)
                else:
                    tid, norm_s = classify_fallback(feat)

                vote_win.append((tid, norm_s))
                history.append((tid, norm_s[tid]))

                votes      = Counter(t for t, _ in vote_win)
                stable_tid = votes.most_common(1)[0][0]
                avg_norm   = {t: float(np.mean([n[t] for _, n in vote_win]))
                              for t in THREAD_INFO}

                last_det  = stable_tid
                last_norm = avg_norm
                last_feat = feat

                # Draw TIGHT ring overlay
                rin      = feat["rin"]
                rout     = feat["rout"]
                rmid     = (rin + rout) // 2
                ring_col = THREAD_INFO[stable_tid]["bgr"]

                # Void boundary (grey reference)
                cv2.circle(display, (fx, fy), int(fr),   (80,  80,  80), 1)
                # Pattern ring edges
                cv2.circle(display, (fx, fy), rout, (50,  50,  50), 1)
                cv2.circle(display, (fx, fy), rin,  ring_col, 2)
                cv2.circle(display, (fx, fy), rmid, ring_col, 3)
                cv2.circle(display, (fx, fy), 5,    ring_col, -1)

                # Tight ring tint
                ovl = np.zeros_like(display)
                ov  = np.zeros(display.shape[:2], np.uint8)
                cv2.circle(ov, (fx, fy), rout, 255, -1)
                cv2.circle(ov, (fx, fy), rin,    0, -1)
                ovl[ov > 0] = list(ring_col)
                display = cv2.addWeighted(display, 1.0, ovl, 0.18, 0)
        else:
            hole_vis = False
            history.append((last_det, 0.0))

        display = draw_ui(display, last_det, last_norm, last_feat,
                          hole_vis, fps, bval,
                          recording, save_path, history, target_tid, model_loaded)

        cv2.imshow("Yarn Cone Inspector v8", display)
        if recording and writer:
            writer.write(display)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key in (ord('1'), ord('2'), ord('3'), ord('4')):
            target_tid = int(chr(key))
            vote_win.clear()
            print(f"Target → {THREAD_INFO[target_tid]['name']}")
        elif key == ord('r'):
            if not recording:
                lbl       = THREAD_INFO[target_tid]['name'].replace(' ', '_')
                save_path = get_save_path(f"T{target_tid}_{lbl}")
                writer    = cv2.VideoWriter(
                    save_path,
                    cv2.VideoWriter_fourcc(*"mp4v"),
                    OUTPUT_FPS, RESOLUTION,
                )
                recording = True
                print(f"Recording → {save_path}")
            else:
                recording = False
                if writer:
                    writer.release()
                    writer = None
                print(f"Saved → {save_path}")
        elif key == ord('s'):
            sp2 = get_save_path(f"snap_T{target_tid}", "jpg")
            cv2.imwrite(sp2, display)
            print(f"Snapshot → {sp2}")

    if recording and writer:
        writer.release()
        print(f"Saved → {save_path}")
    cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
