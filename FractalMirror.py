# pi_fib3d_mask_heading.py
# Raspberry Pi–friendly motion + FAST Fibonacci L-system 3D trails with motion-directed heading
# - Low-res processing, optional frame skip, cheap box blur
# - Sparse Lucas–Kanade flow per ROI to get both energy + average motion heading
# - Adaptive throttling (subsample / seed cap)
# - Fullscreen letterboxed output with persistence trails

import cv2
import numpy as np
from collections import deque
import math, hashlib

WIN_MAIN = "Debug (low-res view)"
WIN_CTRL = "Controls"
WIN_MASK = "Fullscreen Mask + Fib 3D"

# ---------- Pi defaults ----------
PROC_WIDTH   = 448     # 384–480 works well on Pi
DEFAULT_SKIP = 1       # process 1, skip 1 (0 = no skip)

# ---------- Utils ----------
def detect_screen_size(default_w=1920, default_h=1080):
    try:
        import tkinter as tk
        root = tk.Tk(); root.withdraw()
        w, h = root.winfo_screenwidth(), root.winfo_screenheight()
        root.destroy()
        return int(w), int(h)
    except Exception:
        return default_w, default_h

def oddize(n: int) -> int:
    n = max(1, int(n))
    return n if n % 2 == 1 else n + 1

def preprocess_boxblur(frame, width=PROC_WIDTH, blur_k=5):
    h, w = frame.shape[:2]
    scale = width / float(w)
    fr = cv2.resize(frame, (width, int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    k = max(3, int(blur_k));  k += (k % 2 == 0)
    gray = cv2.blur(gray, (k, k))   # cheaper than Gaussian
    return fr, gray

def show_fullscreen_letterbox(winname, img, screen_w, screen_h):
    h, w = img.shape[:2]
    aspect = w / float(h); screen_aspect = screen_w / float(screen_h)
    if aspect > screen_aspect:
        new_w = screen_w; new_h = int(screen_w / aspect)
    else:
        new_h = screen_h; new_w = int(screen_h * aspect)
    resized = cv2.resize(img, (new_w, new_h),
                         interpolation=cv2.INTER_AREA if max(h,w)>1200 else cv2.INTER_NEAREST)
    canvas = np.zeros((screen_h, screen_w, 3), dtype=np.uint8)
    y_off = (screen_h - new_h)//2; x_off = (screen_w - new_w)//2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    cv2.namedWindow(winname, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(winname, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(winname, canvas)

def rng_from_point(x, y):
    h = hashlib.sha256(f"{x},{y}".encode()).digest()
    seed = int.from_bytes(h[:8], "little") % (2**32)
    return np.random.RandomState(seed)

def hsv_to_bgr(h, s, v):
    hsv = np.uint8([[[int(h)%180, int(s), int(v)]]])
    return tuple(int(x) for x in cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0])

# ---------- Motion mask ----------
def motion_mask(gr_now, gr_past, thresh_val, erode_iter, dilate_iter, erode_k, dilate_k, min_area):
    diff = cv2.absdiff(gr_now, gr_past)
    _, th = cv2.threshold(diff, thresh_val, 255, cv2.THRESH_BINARY)
    if erode_iter > 0:
        ek = oddize(erode_k); th = cv2.erode(th, np.ones((ek, ek), np.uint8), iterations=erode_iter)
    if dilate_iter > 0:
        dk = oddize(dilate_k); th = cv2.dilate(th, np.ones((dk, dk), np.uint8), iterations=dilate_iter)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes, seeds = [], []
    for c in cnts:
        area = cv2.contourArea(c)
        if area >= min_area:
            x, y, w, h = cv2.boundingRect(c)
            boxes.append((x, y, w, h))
            M = cv2.moments(c)
            if M["m00"] != 0:
                cx = int(M["m10"]/M["m00"]); cy = int(M["m01"]/M["m00"])
            else:
                cx, cy = x + w//2, y + h//2
            seeds.append((cx, cy, area, w, h, x, y))
    return th, boxes, seeds

# ---------- Sparse LK flow: mean vector + energy ----------
def lk_flow_stats(prev_gray, curr_gray, step=20, win=11):
    """Returns (mean_dx, mean_dy, mean_speed). Cheap & robust on Pi."""
    H, W = curr_gray.shape
    if H < 8 or W < 8:
        return 0.0, 0.0, 0.0
    ys, xs = np.mgrid[step//2:H:step, step//2:W:step].astype(np.float32)
    if xs.size == 0:
        return 0.0, 0.0, 0.0
    pts0 = np.stack([xs.ravel(), ys.ravel()], axis=1).reshape(-1,1,2)
    pts1, st, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pts0, None,
                                           winSize=(win, win), maxLevel=2,
                                           criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT, 10, 0.03))
    if pts1 is None or st is None:
        return 0.0, 0.0, 0.0
    good = st.ravel()==1
    if not np.any(good):
        return 0.0, 0.0, 0.0
    v = (pts1[good]-pts0[good]).reshape(-1,2)
    mean_vec = v.mean(axis=0)  # (dx, dy) in image coords (y down +)
    mag = float(np.linalg.norm(v, axis=1).mean()) if v.size else 0.0
    return float(mean_vec[0]), float(mean_vec[1]), mag

# ---------- FAST Fibonacci L-system (vectorized polyline + cache) ----------
_fib_cache_word = {}
_fib_cache_poly = {}

def fib_word(iterations:int) -> str:
    if iterations in _fib_cache_word:
        return _fib_cache_word[iterations]
    a, b = "A", "AB"
    if iterations <= 0: _fib_cache_word[0] = a; return a
    if iterations == 1: _fib_cache_word[1] = b; return b
    w_prev, w_curr = a, b
    for _ in range(2, iterations+1):
        w_prev, w_curr = w_curr, w_curr + w_prev
    _fib_cache_word[iterations] = w_curr
    return w_curr

def fib_polyline(iterations:int, angle_deg:float, step:int, max_steps:int, subsample:int) -> np.ndarray:
    subsample = max(1, int(subsample)); step = max(1, int(step))
    word = fib_word(iterations)
    if max_steps > 0: word = word[:max_steps]
    key = (iterations, int(round(angle_deg*100)), step, subsample, len(word))
    if key in _fib_cache_poly:
        return _fib_cache_poly[key]
    turns = np.frombuffer(word.encode('ascii'), dtype=np.uint8)
    signs = np.where(turns == 65, 1.0, -1.0)    # A:+1, B:-1
    heading_deg = np.cumsum(signs)*angle_deg
    heading_rad = np.deg2rad(heading_deg)
    dx = np.cos(heading_rad)*step
    dy = -np.sin(heading_rad)*step            # image coords y+
    x = np.cumsum(dx); y = np.cumsum(dy)
    pts = np.stack([x, y], axis=1).astype(np.float32)
    pts = np.vstack([np.array([[0.0,0.0]], np.float32), pts])
    if subsample > 1 and len(pts) > subsample:
        pts = pts[::subsample]
    _fib_cache_poly[key] = pts
    return pts

def draw_polyline_3d(canvas_bgr, base_pts_rel, cx, cy, color=(0,255,0), thickness=3,
                     shadow_offset=(6,6), shadow_blur=11, bevel=2, heading_offset_deg=0.0):
    if base_pts_rel is None or len(base_pts_rel) < 2: return
    if heading_offset_deg != 0:
        ang = math.radians(heading_offset_deg)
        R = np.array([[ math.cos(ang), -math.sin(ang)],
                      [ math.sin(ang),  math.cos(ang)]], np.float32)
        pts = (base_pts_rel.astype(np.float32) @ R.T)
    else:
        pts = base_pts_rel.astype(np.float32)
    pts[:,0] += cx; pts[:,1] += cy
    pts_i = np.round(pts).astype(np.int32).reshape(-1,1,2)
    H, W = canvas_bgr.shape[:2]
    # Shadow
    if shadow_blur > 0 and (shadow_offset[0] or shadow_offset[1]):
        sh = np.zeros((H,W), np.uint8)
        cv2.polylines(sh, [pts_i + np.array([shadow_offset[0], shadow_offset[1]])], False, 255, thickness, lineType=cv2.LINE_AA)
        sh = cv2.GaussianBlur(sh, (oddize(shadow_blur), oddize(shadow_blur)), 0)
        sh3 = cv2.merge([sh,sh,sh]); shadow_color = (30,30,30)
        canvas_bgr[:] = np.where(sh3>0, (canvas_bgr*0.8 + np.array(shadow_color, np.float32)*0.2).astype(np.uint8), canvas_bgr)
    # Main + bevel
    cv2.polylines(canvas_bgr, [pts_i], False, color, thickness, lineType=cv2.LINE_AA)
    if bevel > 0 and thickness - bevel >= 1:
        light = tuple(int(min(255, c*1.3)) for c in color)
        cv2.polylines(canvas_bgr, [pts_i], False, light, max(1, thickness - bevel), lineType=cv2.LINE_AA)

def draw_fib_fast_3d_on_seed(canvas_bgr, seed, cfg, rs, energy=0.0, motion_angle_deg=None):
    cx, cy, area, w, h, x0, y0 = seed
    # Color
    mode = cfg["color_mode"]
    if mode == 0: base_color = (0,255,0)
    elif mode == 1: base_color = hsv_to_bgr(int(rs.uniform(0,179)), 255, 255)
    else:
        v = int(np.clip((area**0.5)*0.6, 80, 255)); base_color = (0, v, 255)
    if energy > 0:
        hue_boost = int(np.clip(120*energy, 0, 120))
        base_color = hsv_to_bgr((80 + hue_boost) % 180, 255, 255)

    # Size → step
    base_len = max(cfg["min_len"], int(0.30 * max(w, h)))
    step = max(1, int(base_len * (cfg["fib_step_pct"] / 100.0)))
    rel_pts = fib_polyline(cfg["fib_iter"], cfg["fib_angle"], step, cfg["fib_steps"], cfg["fib_subsample"])

    # Thickness vs energy
    thick = int(np.clip(cfg["thickness"] * (1.0 + 0.8*energy), 2, 10))

    # Heading
    if cfg["head_mode"] == 1 and motion_angle_deg is not None:
        # Blend motion heading with residual jitter
        jitter = rs.uniform(0, 360) * (cfg["fib_head_jitter_pct"]/100.0)
        heading = (motion_angle_deg * (cfg["head_gain_pct"]/100.0) + jitter) % 360.0
    else:
        heading = rs.uniform(0, 360) * (cfg["fib_head_jitter_pct"]/100.0)

    draw_polyline_3d(canvas_bgr, rel_pts, cx, cy,
                     color=base_color, thickness=thick,
                     shadow_offset=(cfg["shadow_dx"], cfg["shadow_dy"]),
                     shadow_blur=cfg["shadow_blur"], bevel=cdf["bevel"] if False else cfg["bevel"],
                     heading_offset_deg=heading)

# ---------- Main ----------
def main(cam_index=0, width=PROC_WIDTH, initial_delay=5):
    cv2.setUseOptimized(True)
    try: cv2.ocl.setUseOpenCL(True)
    except Exception: pass

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    screen_w, screen_h = detect_screen_size()
    buffer = deque(maxlen=2000)
    persist_layer = None
    prev_gr = None
    frame_ix = 0

    cv2.namedWindow(WIN_MAIN); cv2.namedWindow(WIN_CTRL)

    # Motion controls
    cv2.createTrackbar("Delay(fr)",  WIN_CTRL, initial_delay, 300,  lambda v: None)
    cv2.createTrackbar("Thresh",     WIN_CTRL, 25,            100,  lambda v: None)
    cv2.createTrackbar("MinArea",    WIN_CTRL, 2000,          30000,lambda v: None)
    cv2.createTrackbar("ErodeItr",   WIN_CTRL, 1,             3,    lambda v: None)
    cv2.createTrackbar("DilateItr",  WIN_CTRL, 1,             3,    lambda v: None)
    cv2.createTrackbar("ErodeK",     WIN_CTRL, 3,             7,    lambda v: None)
    cv2.createTrackbar("DilateK",    WIN_CTRL, 3,             7,    lambda v: None)
    cv2.createTrackbar("BlurK",      WIN_CTRL, 5,             21,   lambda v: None)
    cv2.createTrackbar("FrameSkip",  WIN_CTRL, DEFAULT_SKIP,  3,    lambda v: None)

    # Mode: 0=mask-only; 1=ROI LK (energy + heading)
    cv2.createTrackbar("Mode",       WIN_CTRL, 1,             1,    lambda v: None)

    # Fib 3D
    cv2.createTrackbar("MaxSeeds",   WIN_CTRL, 6,    30,  lambda v: None)
    cv2.createTrackbar("Thick",      WIN_CTRL, 3,    8,   lambda v: None)
    cv2.createTrackbar("ColorMode",  WIN_CTRL, 1,    2,   lambda v: None)
    cv2.createTrackbar("MinLen",     WIN_CTRL, 6,    60,  lambda v: None)
    cv2.createTrackbar("FibIter",    WIN_CTRL, 8,    12,  lambda v: None)
    cv2.createTrackbar("FibAngle",   WIN_CTRL, 137,  179, lambda v: None)
    cv2.createTrackbar("FibSteps",   WIN_CTRL, 1200, 5000,lambda v: None)
    cv2.createTrackbar("FibStep%",   WIN_CTRL, 28,   120, lambda v: None)
    cv2.createTrackbar("Subsample",  WIN_CTRL, 3,    12,  lambda v: None)

    # Heading controls
    cv2.createTrackbar("HeadMode",   WIN_CTRL, 1,    1,   lambda v: None)  # 0=jitter, 1=motion-directed
    cv2.createTrackbar("HeadGain%",  WIN_CTRL, 80,   100, lambda v: None)  # 0..100 (blend strength)
    cv2.createTrackbar("HeadJitr%",  WIN_CTRL, 25,   100, lambda v: None)  # residual randomness

    # 3D look + trails
    cv2.createTrackbar("ShadowDX",   WIN_CTRL, 6,    20,  lambda v: None)
    cv2.createTrackbar("ShadowDY",   WIN_CTRL, 6,    20,  lambda v: None)
    cv2.createTrackbar("ShadowBlur", WIN_CTRL, 11,   41,  lambda v: None)
    cv2.createTrackbar("Bevel",      WIN_CTRL, 2,    6,   lambda v: None)
    cv2.createTrackbar("TrailDecay", WIN_CTRL, 12,   20,  lambda v: None)

    paused = False
    print("Keys: p pause | q quit")

    while True:
        ok, frame = cap.read()
        if not ok: break
        frame_ix += 1

        # Frame skipping
        frame_skip = cv2.getTrackbarPos("FrameSkip", WIN_CTRL)
        if frame_skip and (frame_ix % (frame_skip + 1) != 0):
            if persist_layer is not None:
                show_fullscreen_letterbox(WIN_MASK, persist_layer, screen_w, screen_h)
            if cv2.waitKey(1) & 0xFF == ord('q'): break
            continue

        if paused:
            if cv2.waitKey(1) & 0xFF == ord('p'): paused = not paused
            continue

        tick0 = cv2.getTickCount()

        # Read sliders
        delay      = cv2.getTrackbarPos("Delay(fr)", WIN_CTRL)
        thresh_val = max(1, cv2.getTrackbarPos("Thresh", WIN_CTRL))
        min_area   = max(1, cv2.getTrackbarPos("MinArea", WIN_CTRL))
        er_it      = cv2.getTrackbarPos("ErodeItr", WIN_CTRL)
        di_it      = cv2.getTrackbarPos("DilateItr", WIN_CTRL)
        er_k       = cv2.getTrackbarPos("ErodeK", WIN_CTRL)
        di_k       = cv2.getTrackbarPos("DilateK", WIN_CTRL)
        blur_k     = cv2.getTrackbarPos("BlurK", WIN_CTRL)
        mode       = cv2.getTrackbarPos("Mode", WIN_CTRL)

        fr, gr = preprocess_boxblur(frame, width, blur_k=blur_k)
        buffer.append((fr, gr))
        if persist_layer is None or persist_layer.shape[:2] != fr.shape[:2]:
            persist_layer = np.zeros_like(fr)

        if len(buffer) <= delay:
            vis = fr.copy()
            cv2.putText(vis, f"Buffering... {len(buffer)}/{delay}", (10, 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,255,255), 2)
            cv2.imshow(WIN_MAIN, vis)
            show_fullscreen_letterbox(WIN_MASK, persist_layer, screen_w, screen_h)
            prev_gr = gr.copy()
            if cv2.waitKey(1) & 0xFF == ord('p'): paused = not paused
            continue

        # Mask (current vs delayed)
        past_fr, past_gr = buffer[-1 - delay] if delay > 0 else buffer[-1]
        mask, boxes, seeds = motion_mask(gr, past_gr, thresh_val, er_it, di_it, er_k, di_k, min_area)

        # Adaptive throttling (pre-fractal)
        elapsed_ms = (cv2.getTickCount() - tick0) * 1000.0 / cv2.getTickFrequency()
        dyn_sub = 1 + int(min(8, elapsed_ms / 8.0))
        dyn_reduce = int(elapsed_ms / 6.0)

        # Fib config
        cfg = {
            "max_seeds":   max(2, max(1, cv2.getTrackbarPos("MaxSeeds", WIN_CTRL)) - dyn_reduce),
            "thickness":   max(1, cv2.getTrackbarPos("Thick", WIN_CTRL)),
            "color_mode":  cv2.getTrackbarPos("ColorMode", WIN_CTRL),
            "min_len":     max(1, cv2.getTrackbarPos("MinLen", WIN_CTRL)),
            "fib_iter":    max(1, cv2.getTrackbarPos("FibIter", WIN_CTRL)),
            "fib_angle":   max(1, cv2.getTrackbarPos("FibAngle", WIN_CTRL)),
            "fib_steps":   max(50, cv2.getTrackbarPos("FibSteps", WIN_CTRL)),
            "fib_step_pct":max(1, cv2.getTrackbarPos("FibStep%", WIN_CTRL)),
            "fib_subsample":max(max(1, cv2.getTrackbarPos("Subsample", WIN_CTRL)), dyn_sub),
            "fib_head_jitter_pct": max(0, cv2.getTrackbarPos("HeadJitr%", WIN_CTRL)),
            "head_mode":   cv2.getTrackbarPos("HeadMode", WIN_CTRL),    # 0=jitter, 1=motion
            "head_gain_pct":max(0, cv2.getTrackbarPos("HeadGain%", WIN_CTRL)),
            "shadow_dx":   cv2.getTrackbarPos("ShadowDX", WIN_CTRL),
            "shadow_dy":   cv2.getTrackbarPos("ShadowDY", WIN_CTRL),
            "shadow_blur": oddize(cv2.getTrackbarPos("ShadowBlur", WIN_CTRL)),
            "bevel":       cv2.getTrackbarPos("Bevel", WIN_CTRL),
        }

        # -------- Debug view --------
        vis = fr.copy()
        for (x, y, w, h) in boxes[:min(12, len(boxes))]:
            cv2.rectangle(vis, (x, y), (x + w, y + h), (60, 220, 60), 2)
        cv2.putText(vis,
                    f"Dly:{delay} Th:{thresh_val} Blur:{oddize(blur_k)} "
                    f"Sub:{cfg['fib_subsample']} Seeds<={cfg['max_seeds']} Mode:{mode}",
                    (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (80, 220, 80), 2)
        cv2.imshow(WIN_MAIN, vis)

        # -------- Trails + masked fib 3D --------
        decay = np.clip(cv2.getTrackbarPos("TrailDecay", WIN_CTRL)/20.0, 0.05, 1.0)
        faded = (persist_layer.astype(np.float32) * decay).astype(np.uint8)

        new_layer = np.zeros_like(fr)

        if seeds:
            seeds_sorted = sorted(seeds, key=lambda s: s[2], reverse=True)[:cfg["max_seeds"]]
            for seed in seeds_sorted:
                rs = rng_from_point(seed[0], seed[1])

                energy = 0.0; motion_angle = None
                if mode == 1 and prev_gr is not None:
                    x0, y0 = seed[5], seed[6]; w, h = seed[3], seed[4]
                    pad = 6
                    xa = max(0, x0 + pad); ya = max(0, y0 + pad)
                    xb = min(gr.shape[1], x0 + w - pad); yb = min(gr.shape[0], y0 + h - pad)
                    if xb - xa > 8 and yb - ya > 8:
                        dx, dy, mag = lk_flow_stats(prev_gr[ya:yb, xa:xb], gr[ya:yb, xa:xb], step=20, win=11)
                        energy = mag
                        # Convert (dx,dy) to visual heading; y axis is down, so invert sign for "up-is-positive"
                        if abs(dx) + abs(dy) > 1e-3:
                            motion_angle = (math.degrees(math.atan2(-dy, dx)) + 360.0) % 360.0

                draw_fib_fast_3d_on_seed(new_layer, seed, cfg, rs, energy=energy, motion_angle_deg=motion_angle)

        # Gate by mask (show only where motion is)
        mask_color = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        new_layer = cv2.bitwise_and(new_layer, mask_color)

        persist_layer = cv2.addWeighted(faded, 1.0, new_layer, 1.0 - decay, 0)
        show_fullscreen_letterbox(WIN_MASK, persist_layer, screen_w, screen_h)

        prev_gr = gr.copy()

        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'): break
        if k == ord('p'): paused = not paused

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    # pip install opencv-python numpy
    # python pi_fib3d_mask_heading.py
    main()
