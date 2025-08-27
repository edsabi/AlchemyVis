# motionmask.py
# pip install opencv-python numpy
# python motionmask.py
import cv2
import numpy as np
import random
from collections import deque
from math import pi

WIN_MAIN = "Preview"
WIN_MASK = "Motion mask (Fullscreen Letterboxed)"
WIN_VIZ  = "Visuals (fullscreen)"

# -------------------- utils --------------------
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

def show_fullscreen_letterbox(winname, img, screen_w, screen_h):
    h, w = img.shape[:2]
    aspect = w / float(h); screen_aspect = screen_w / float(screen_h)
    if aspect > screen_aspect:
        new_w = screen_w; new_h = int(screen_w / aspect)
    else:
        new_h = screen_h; new_w = int(screen_h * aspect)
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_NEAREST)
    if img.ndim == 2:
        canvas = np.zeros((screen_h, screen_w), dtype=np.uint8)
    else:
        canvas = np.zeros((screen_h, screen_w, img.shape[2]), dtype=img.dtype)
    y_off = (screen_h - new_h) // 2; x_off = (screen_w - new_w) // 2
    canvas[y_off:y_off+new_h, x_off:x_off+new_w] = resized
    cv2.namedWindow(winname, cv2.WINDOW_NORMAL)
    cv2.setWindowProperty(winname, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
    cv2.imshow(winname, canvas)

# -------------------- core pipeline --------------------
def preprocess(frame, width=640, blur_k=0):
    h, w = frame.shape[:2]
    scale = width / float(w)
    fr = cv2.resize(frame, (width, int(h * scale)), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY)
    bk = oddize(blur_k)
    if bk > 1:
        gray = cv2.GaussianBlur(gray, (bk, bk), 0)
    return fr, gray

def motion_mask(gr_now, gr_past, thresh_val, erode_iter, dilate_iter, erode_k, dilate_k, min_area):
    diff = cv2.absdiff(gr_now, gr_past)
    _, th = cv2.threshold(diff, max(1, thresh_val), 255, cv2.THRESH_BINARY)
    if erode_iter > 0:
        ek = oddize(erode_k); th = cv2.erode(th, np.ones((ek, ek), np.uint8), iterations=erode_iter)
    if dilate_iter > 0:
        dk = oddize(dilate_k); th = cv2.dilate(th, np.ones((dk, dk), np.uint8), iterations=dilate_iter)
    cnts, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mask = np.zeros_like(th)
    boxes = []
    for c in cnts:
        if cv2.contourArea(c) >= max(0, min_area):
            x,y,w,h = cv2.boundingRect(c)
            boxes.append((x,y,w,h))
            cv2.drawContours(mask, [c], -1, 255, thickness=-1)
    return mask, boxes

# -------------------- edges (magnitude + color) --------------------
# EdgeMode: 0=None, 1=Canny, 2=Sobel (default), 3=Scharr, 4=LoG
def edge_magnitude(gray, mode=2, t1=65, t2=89, sobel_k=3, log_k=5, log_th=20):
    if mode == 1:  # Canny
        e = cv2.Canny(gray, t1, t2)
    elif mode == 2:  # Sobel
        k = oddize(sobel_k)
        gx = cv2.Sobel(gray, cv2.CV_16S, 1, 0, ksize=k)
        gy = cv2.Sobel(gray, cv2.CV_16S, 0, 1, ksize=k)
        e = cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5, cv2.convertScaleAbs(gy), 0.5, 0)
    elif mode == 3:  # Scharr
        gx = cv2.Scharr(gray, cv2.CV_16S, 1, 0)
        gy = cv2.Scharr(gray, cv2.CV_16S, 0, 1)
        e = cv2.addWeighted(cv2.convertScaleAbs(gx), 0.5, cv2.convertScaleAbs(gy), 0.5, 0)
    elif mode == 4:  # LoG
        k = oddize(log_k)
        g = cv2.GaussianBlur(gray, (k, k), 0)
        lap = cv2.Laplacian(g, cv2.CV_16S, ksize=k)
        e = cv2.convertScaleAbs(lap)
        if log_th > 0:
            _, e = cv2.threshold(e, log_th, 255, cv2.THRESH_TOZERO)
    else:
        e = np.zeros_like(gray, dtype=np.uint8)
    return e

CMAPS = ["TURBO","VIRIDIS","PLASMA","INFERNO","MAGMA","CIVIDIS","JET","HSV","HOT","PINK","RAINBOW"]

def colorize_edges(e, color_mode=0, cmap_idx=0, hue=100, sat=255, val_gain=100, invert=0):
    # unify intensity gain for both modes
    if val_gain != 100:
        e = np.clip(e.astype(np.float32) * (val_gain/100.0), 0, 255).astype(np.uint8)
    if invert == 1:
        e = cv2.bitwise_not(e)
    if color_mode == 0:  # Colormap
        name = CMAPS[int(cmap_idx) % len(CMAPS)]
        cmap_id = getattr(cv2, f"COLORMAP_{name}", cv2.COLORMAP_JET)
        try:
            return cv2.applyColorMap(e, cmap_id)
        except Exception:
            return cv2.applyColorMap(e, cv2.COLORMAP_JET)
    else:  # HSV Tint
        H = np.full_like(e, int(hue), dtype=np.uint8)       # 0..179
        S = np.full_like(e, int(sat), dtype=np.uint8)       # 0..255
        hsv = cv2.merge([H, S, e])                          # use 'e' as V after gain/invert
        return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def edge_bloom(edge_rgb, radius=21):
    k = oddize(max(1, int(radius)))
    return cv2.GaussianBlur(edge_rgb, (k, k), 0)

# -------------------- particles: rain + motion emit + COLOR CONTROL --------------------
def hsv_to_bgr(h, s, v):
    h = float(h % 1.0) * 6.0
    i = int(h); f = h - i
    p = v * (1.0 - s); q = v * (1.0 - f*s); t = v * (1.0 - (1.0 - f)*s)
    if i == 0: r, g, b = v, t, p
    elif i == 1: r, g, b = q, v, p
    elif i == 2: r, g, b = p, v, t
    elif i == 3: r, g, b = p, q, v
    elif i == 4: r, g, b = t, p, v
    else: r, g, b = v, p, q
    return int(b*255), int(g*255), int(r*255)

class SandParticles:
    def __init__(self, w, h, count=900, speed=5.8, size=2):
        self.w, self.h = w, h
        self.count = int(max(10, count))
        self.size = max(1, int(size))
        self.x  = np.random.rand(self.count).astype(np.float32) * (w-1)
        self.y  = np.random.rand(self.count).astype(np.float32) * (h-1)
        ang = np.random.rand(self.count).astype(np.float32) * 2*pi
        self.vx = np.cos(ang).astype(np.float32) * speed*0.1
        self.vy = np.sin(ang).astype(np.float32) * speed*0.1
        self.t = 0.0
        self.hue0 = random.random()

    def reseed_anywhere(self):
        self.x  = np.random.rand(self.count).astype(np.float32) * (self.w-1)
        self.y  = np.random.rand(self.count).astype(np.float32) * (self.h-1)
        self.vx *= 0; self.vy *= 0

    def clear_bottom(self):
        self.vx *= 0; self.vy *= 0

    def emit_from_mask(self, mask, flow, per_frame=100, jitter=3, speed=3.0, use_flow=True):
        ys, xs = np.where(mask > 0)
        n_src = len(xs)
        if n_src == 0 or per_frame <= 0:
            return
        n = int(min(per_frame, n_src, self.count))
        choose_src = np.random.choice(n_src, n, replace=False)
        px = xs[choose_src].astype(np.float32)
        py = ys[choose_src].astype(np.float32)
        pidx = np.random.choice(self.count, n, replace=False)
        j = float(jitter)
        if j > 0:
            px += np.random.uniform(-j, j, n).astype(np.float32)
            py += np.random.uniform(-j, j, n).astype(np.float32)
        px = np.clip(px, 0, self.w-1); py = np.clip(py, 0, self.h-1)
        self.x[pidx] = px; self.y[pidx] = py
        if use_flow and flow is not None:
            xi = px.astype(np.int32).clip(0, self.w-1); yi = py.astype(np.int32).clip(0, self.h-1)
            fx = flow[...,0][yi, xi]; fy = flow[...,1][yi, xi]
            self.vx[pidx] = fx * speed; self.vy[pidx] = fy * speed
        else:
            ang = np.random.rand(n).astype(np.float32) * 2*pi
            self.vx[pidx] = np.cos(ang) * (speed*0.3)
            self.vy[pidx] = np.sin(ang) * (speed*0.3)

    def step_physics(self, flow, mask, push_gain, push_thr, gravity, drag,
                     bounce, floor_pct, ground_fric,
                     rain_mode=True, respawn_top_pct=0.10):
        self.t += 0.01
        h, w = self.h, self.w
        if flow is not None:
            xi = self.x.astype(np.int32).clip(0, w-1)
            yi = self.y.astype(np.int32).clip(0, h-1)
            fx = flow[...,0][yi, xi]
            fy = flow[...,1][yi, xi]
            mag2 = fx*fx + fy*fy
            msk = (mask[yi, xi] > 0) & (mag2 >= (push_thr*push_thr))
            if np.any(msk):
                self.vx[msk] += push_gain * fx[msk]
                self.vy[msk] += push_gain * fy[msk]
        self.vy += gravity
        if drag > 0:
            self.vx *= (1.0 - drag)
            self.vy *= (1.0 - drag)
        xn = self.x + self.vx
        yn = self.y + self.vy
        left = xn < 0; right = xn > (w-1)
        self.vx[left] *= -1.0; self.vx[right] *= -1.0
        xn[left] = 0; xn[right] = w-1
        if rain_mode:
            bottom = h-1
            top_band = max(1, int(np.clip(respawn_top_pct, 0.0, 1.0)*h))
            out_bot = yn >= bottom
            if np.any(out_bot):
                yn[out_bot] = np.random.randint(0, top_band, size=out_bot.sum())
                xn[out_bot] = np.random.randint(0, w, size=out_bot.sum())
                self.vx[out_bot] *= 0.0
                self.vy[out_bot] *= 0.0
            out_top = yn < 0
            if np.any(out_top):
                yn[out_top] = np.random.randint(0, top_band, size=out_top.sum())
        else:
            top = yn < 0
            self.vy[top] *= -1.0
            yn[top] = 0
            floor_y = int((1.0 - np.clip(floor_pct, 0.0, 1.0)) * (h-1))
            hit = yn >= floor_y
            yn[hit]  = floor_y
            self.vy[hit] = -np.abs(self.vy[hit]) * bounce
            self.vx[hit] *= (1.0 - ground_fric)
            tiny = hit & (np.abs(self.vy) < 0.04)
            self.vy[tiny] = 0
        self.x = xn; self.y = yn

    def get_colors(self, mode=0, hue=100, sat=255, val_gain=160):
        # mode: 0=Rainbow dynamic, 1=Tint (HSV)
        if mode == 0:
            hues = ((self.hue0 + (self.x + self.y)*0.001 + self.t*0.25) % 1.0).astype(np.float32)
            return [hsv_to_bgr(float(h), 0.85, 1.0) for h in hues]
        else:
            # clamp brightness 0..2.0 → 0..1.0 for display
            v = max(0.0, min(2.0, val_gain/100.0))
            bgr = hsv_to_bgr(hue/179.0, sat/255.0, min(1.0, v))
            return [bgr] * self.count

    def render(self, trail_img, trail_decay, psize, show_dots=True,
               color_mode=0, hue=100, sat=255, val_gain=160):
        if 0.0 <= trail_decay < 1.0:
            cv2.multiply(trail_img, np.array([trail_decay], dtype=np.float32), dst=trail_img)
        dot = np.zeros_like(trail_img, dtype=np.uint8)
        xi = self.x.astype(np.int32).clip(0, self.w-1)
        yi = self.y.astype(np.int32).clip(0, self.h-1)
        colors = self.get_colors(mode=color_mode, hue=hue, sat=sat, val_gain=val_gain)
        s = max(1, int(psize)); half = s//2
        for i in range(self.count):
            x0 = max(0, xi[i]-half); x1 = min(self.w, xi[i]+half+1)
            y0 = max(0, yi[i]-half); y1 = min(self.h, yi[i]+half+1)
            dot[y0:y1, x0:x1] = colors[i]
        trail_img[:] = cv2.add(trail_img, dot)
        return trail_img, dot

# -------------------- dancer layer: flow ribbons --------------------
def flow_ribbons(prev_gray, gray, mask, step=12, thr=1.0, scale=3.0):
    """Always returns (layer_img, flow)."""
    h, w = gray.shape[:2]
    if prev_gray is None:
        empty = np.zeros((h, w, 3), dtype=np.uint8)
        return empty, None
    flow = cv2.calcOpticalFlowFarneback(prev_gray, gray, None,
                                        pyr_scale=0.5, levels=3, winsize=15,
                                        iterations=2, poly_n=5, poly_sigma=1.2, flags=0)
    fx, fy = flow[...,0], flow[...,1]
    mag, ang = cv2.cartToPolar(fx, fy)
    out = np.zeros((h, w, 3), dtype=np.uint8)
    st = max(2, int(step))
    for y in range(0, h, st):
        for x in range(0, w, st):
            if mask[y, x] == 0: continue
            m = mag[y, x]
            if m < thr: continue
            dx = int(fx[y, x]*scale); dy = int(fy[y, x]*scale)
            x2 = int(np.clip(x+dx, 0, w-1)); y2 = int(np.clip(y+dy, 0, h-1))
            hue = float((ang[y, x]/(2*pi)) % 1.0)
            val = float(min(1.0, 0.5 + m/(thr*2.0)))
            color = hsv_to_bgr(hue, 0.9, val)
            cv2.line(out, (x, y), (x2, y2), color, 1, cv2.LINE_AA)
    mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    out = cv2.bitwise_and(out, mask3)
    return out, flow

# -------------------- paged controls --------------------
PAGE_TITLES = {
    0: "P1: Motion + Edges",
    1: "P2: Particles + Emit + Color",
    2: "P3: Physics + Flow + Blend + Mask (Rain)"
}

def make_controls(page, state):
    win = f"Controls ({PAGE_TITLES[page]})"
    try: cv2.destroyWindow(win)
    except: pass
    cv2.namedWindow(win)
    def add(name, maxv): cv2.createTrackbar(name, win, int(state[name]), int(maxv), lambda v: None)
    if page == 0:
        add("Delay(fr)", 300); add("Thresh", 100); add("MinArea", 20000)
        add("ErodeItr", 10); add("DilateItr", 10); add("ErodeK", 31); add("DilateK", 31); add("BlurK", 31)
        add("Mirror", 1)
        add("EdgeMode", 4)      # 0=None 1=Canny 2=Sobel 3=Scharr 4=LoG
        add("CannyT1", 255); add("CannyT2", 255)
        add("SobelK", 31); add("LoGK", 31); add("LoGTh", 255)
        add("EdgeColorMode", 1)   # 0=Colormap, 1=Tint(HSV)
        add("EdgeCMap", len(CMAPS)-1)
        add("EdgeHue", 179); add("EdgeSat", 255); add("EdgeValGain", 200)
        add("EdgeInvert", 1)
    elif page == 1:
        add("Particles", 4000); add("Speed", 80); add("PSize", 20)
        add("Trail", 99); add("ShowDots", 1)
        add("EmitOnMotion", 1); add("EmitRate", 500); add("EmitJitter", 30); add("EmitSpeed", 100); add("EmitUseFlow", 1)
        # particle color controls
        add("PartColorMode", 1)  # 0=Rainbow, 1=Tint
        add("PartHue", 179); add("PartSat", 255); add("PartValGain", 200)
    else:
        add("RainMode", 1); add("RespawnTop%", 50)
        add("Gravity", 100); add("Bounce", 100); add("Drag", 100)
        add("Floor%", 100); add("GroundFric", 100)
        add("PushGain", 100); add("PushThr", 50)
        add("FlowStep", 30); add("FlowLen", 80); add("FlowThr", 50); add("FlowAlpha", 100)
        add("BloomK", 51); add("BloomAlpha", 100); add("EchoDecay", 99); add("EchoAlpha", 100)
        add("PartAlpha", 100); add("DotAlpha", 100); add("EdgeAlpha", 100); add("MainAlpha", 100)
        add("MaskCombined", 1); add("SandMask", 1); add("EdgesMask", 1)
    return win

def read_controls(win, names, state):
    for n in names:
        try: state[n] = cv2.getTrackbarPos(n, win)
        except: pass

# -------------------- main --------------------
def main(cam_index=0, width=640):
    state = {
        # Motion
        "Delay(fr)":7, "Thresh":19, "MinArea":0, "ErodeItr":0, "DilateItr":0, "ErodeK":0, "DilateK":0, "BlurK":0,
        "Mirror":1,
        # Edges
        "EdgeMode":2, "CannyT1":65, "CannyT2":89, "SobelK":3, "LoGK":5, "LoGTh":20,
        "EdgeColorMode":1, "EdgeCMap":0, "EdgeHue":0, "EdgeSat":255, "EdgeValGain":160, "EdgeInvert":0,
        # Particles + emit + color
        "Particles":1000, "Speed":58, "PSize":2, "Trail":90, "ShowDots":1,
        "EmitOnMotion":1, "EmitRate":150, "EmitJitter":6, "EmitSpeed":40, "EmitUseFlow":1,
        "PartColorMode":1, "PartHue":200, "PartSat":255, "PartValGain":160,  # start bluish; tweak to taste
        # Physics + Rain + flow + blend + mask
        "RainMode":1, "RespawnTop%":10,
        "Gravity":30, "Bounce":30, "Drag":5, "Floor%":95, "GroundFric":15,
        "PushGain":30, "PushThr":10,
        "FlowStep":12, "FlowLen":30, "FlowThr":10, "FlowAlpha":70,
        "BloomK":21, "BloomAlpha":60, "EchoDecay":90, "EchoAlpha":60,
        "PartAlpha":70, "DotAlpha":80, "EdgeAlpha":90, "MainAlpha":0,
        "MaskCombined":1, "SandMask":1, "EdgesMask":1    # <<< only show moving by default
    }

    page = 0
    ctrl_win = make_controls(page, state)
    screen_w, screen_h = detect_screen_size()

    cap = cv2.VideoCapture(cam_index)
    if not cap.isOpened():
        raise RuntimeError("Could not open webcam")

    buffer = deque(maxlen=2000)
    paused = False

    particles = None
    trail = None
    prev_gray_flow = None
    edge_echo = None

    print("Keys: [ / ] switch pages | 1/2/3 jump page | p pause | q quit | m overlay | r reseed | x clear")

    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok: break
            fr, gr = preprocess(frame, width, blur_k=state["BlurK"])
            if state["Mirror"] == 1:
                fr = cv2.flip(fr, 1); gr = cv2.flip(gr, 1)

            # read active page sliders
            if page == 0:
                names = ["Delay(fr)","Thresh","MinArea","ErodeItr","DilateItr","ErodeK","DilateK","BlurK",
                         "Mirror","EdgeMode","CannyT1","CannyT2","SobelK","LoGK","LoGTh",
                         "EdgeColorMode","EdgeCMap","EdgeHue","EdgeSat","EdgeValGain","EdgeInvert"]
            elif page == 1:
                names = ["Particles","Speed","PSize","Trail","ShowDots",
                         "EmitOnMotion","EmitRate","EmitJitter","EmitSpeed","EmitUseFlow",
                         "PartColorMode","PartHue","PartSat","PartValGain"]
            else:
                names = ["RainMode","RespawnTop%","Gravity","Bounce","Drag","Floor%","GroundFric","PushGain","PushThr",
                         "FlowStep","FlowLen","FlowThr","FlowAlpha","BloomK","BloomAlpha","EchoDecay","EchoAlpha",
                         "PartAlpha","DotAlpha","EdgeAlpha","MainAlpha","MaskCombined","SandMask","EdgesMask"]
            read_controls(ctrl_win, names, state)

            # motion buffer
            buffer.append((fr, gr))
            delay = max(0, int(state["Delay(fr)"]))
            if len(buffer) <= delay:
                mask = np.zeros_like(gr)
                edge_rgb = np.zeros((gr.shape[0], gr.shape[1], 3), dtype=np.uint8)
            else:
                past_fr, past_gr = buffer[-1-delay] if delay > 0 else buffer[-1]
                mask, boxes = motion_mask(gr, past_gr, state["Thresh"], state["ErodeItr"], state["DilateItr"],
                                          state["ErodeK"], state["DilateK"], state["MinArea"])
                e = edge_magnitude(
                    gr, mode=state["EdgeMode"], t1=state["CannyT1"], t2=state["CannyT2"],
                    sobel_k=state["SobelK"], log_k=state["LoGK"], log_th=state["LoGTh"]
                )
                edge_rgb = colorize_edges(
                    e,
                    color_mode=state["EdgeColorMode"],
                    cmap_idx=min(max(0, state["EdgeCMap"]), len(CMAPS)-1),
                    hue=state["EdgeHue"], sat=state["EdgeSat"],
                    val_gain=max(1, state["EdgeValGain"]),
                    invert=state["EdgeInvert"]
                )

            # flow ribbons (+ flow field)
            flow_layer, flow = flow_ribbons(
                prev_gray_flow, gr, mask,
                step=max(2, state["FlowStep"]),
                thr=max(0.1, state["FlowThr"]/10.0),
                scale=max(0.1, state["FlowLen"]/10.0)
            )

            # init buffers/particles
            if particles is None:
                h, w = gr.shape[:2]
                particles = SandParticles(w, h, count=max(10, state["Particles"]), speed=state["Speed"]/10.0, size=max(1, state["PSize"]))
                trail = np.zeros((h, w, 3), dtype=np.uint8)
                prev_gray_flow = gr.copy()
                edge_echo = np.zeros((h, w, 3), dtype=np.uint8)

            # adapt particle count
            if particles.count != int(state["Particles"]):
                want = max(10, int(state["Particles"]))
                particles.__init__(particles.w, particles.h, count=want, speed=state["Speed"]/10.0, size=max(1, state["PSize"]))
                trail[:] = 0

            # motion-based emission
            if state["EmitOnMotion"] == 1 and len(np.nonzero(mask)[0]) > 0:
                particles.emit_from_mask(
                    mask, flow,
                    per_frame=max(0, int(state["EmitRate"])),
                    jitter=max(0, int(state["EmitJitter"])),
                    speed=max(0.1, state["EmitSpeed"]/10.0),
                    use_flow=bool(state["EmitUseFlow"])
                )

            # physics
            gravity    = state["Gravity"] / 100.0
            drag       = state["Drag"] / 300.0
            bounce     = state["Bounce"] / 100.0
            floor_pct  = state["Floor%"] / 100.0
            gfric      = state["GroundFric"] / 200.0
            push_gain  = state["PushGain"] / 30.0
            push_thr   = state["PushThr"] / 10.0
            rain_mode  = (state["RainMode"] == 1)
            respawn_top = np.clip(state["RespawnTop%"], 0, 50) / 100.0

            particles.step_physics(
                flow, mask, push_gain, push_thr, gravity, drag, bounce, floor_pct, gfric,
                rain_mode=rain_mode, respawn_top_pct=respawn_top
            )

            # render particles (with color controls)
            trail_decay = np.clip(state["Trail"]/100.0, 0.0, 0.99)
            part_trail, part_dots = particles.render(
                trail, trail_decay=trail_decay,
                psize=max(1, state["PSize"]),
                show_dots=bool(state["ShowDots"]),
                color_mode=state["PartColorMode"],
                hue=state["PartHue"], sat=state["PartSat"], val_gain=state["PartValGain"]
            )

            # masking choices
            mask3 = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            if state["SandMask"] == 1:
                part_trail = cv2.bitwise_and(part_trail, mask3)
                part_dots  = cv2.bitwise_and(part_dots,  mask3)
            if state["EdgesMask"] == 1:
                edge_rgb = cv2.bitwise_and(edge_rgb, mask3)

            # bloom + echo on edges
            bloom = edge_bloom(edge_rgb, radius=max(1, state["BloomK"]))
            decay = np.clip(state["EchoDecay"]/100.0, 0.5, 0.99)
            edge_echo = cv2.addWeighted(edge_echo, decay, edge_rgb, 1.0, 0.0)

            # combine layers
            combined = np.zeros_like(part_trail)
            if state["PartAlpha"] > 0: combined = cv2.addWeighted(combined, 1.0, part_trail, state["PartAlpha"]/100.0, 0.0)
            if state["DotAlpha"]  > 0 and state["ShowDots"]==1: combined = cv2.addWeighted(combined, 1.0, part_dots,  state["DotAlpha"]/100.0,  0.0)
            if state["EdgeAlpha"] > 0: combined = cv2.addWeighted(combined, 1.0, edge_rgb,   state["EdgeAlpha"]/100.0, 0.0)
            if state["FlowAlpha"] > 0: combined = cv2.addWeighted(combined, 1.0, flow_layer, state["FlowAlpha"]/100.0, 0.0)
            if state["BloomAlpha"]> 0: combined = cv2.addWeighted(combined, 1.0, bloom,      state["BloomAlpha"]/100.0,0.0)
            if state["EchoAlpha"] > 0: combined = cv2.addWeighted(combined, 1.0, edge_echo,  state["EchoAlpha"]/100.0, 0.0)

            if state["MaskCombined"] == 1:
                combined = cv2.bitwise_and(combined, mask3)

            # show
            show_fullscreen_letterbox(WIN_VIZ, combined, screen_w, screen_h)
            show_fullscreen_letterbox(WIN_MASK, mask, screen_w, screen_h)

            vis = fr.copy()
            if state["MainAlpha"] > 0:
                vis = cv2.addWeighted(vis, 1.0, combined, state["MainAlpha"]/100.0, 0.0)

            # Edge color previews
            if state["EdgeColorMode"] == 1:
                # hue swatch (Tint)
                sw_h = 24; sw_w = 60
                H = np.full((sw_h, sw_w), int(state["EdgeHue"]), dtype=np.uint8)
                S = np.full((sw_h, sw_w), int(state["EdgeSat"]), dtype=np.uint8)
                V = np.full((sw_h, sw_w), 255, dtype=np.uint8)
                sw = cv2.cvtColor(cv2.merge([H, S, V]), cv2.COLOR_HSV2BGR)
                x0, y0 = 10, 10
                vis[y0:y0+sw_h, x0:x0+sw_w] = sw
                cv2.rectangle(vis, (x0, y0), (x0+sw_w-1, y0+sw_h-1), (255,255,255), 1)
                cv2.putText(vis, "Hue", (x0+sw_w+6, y0+17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1, cv2.LINE_AA)
            else:
                # colormap gradient bar (shows current map + invert/gain)
                bar_w, bar_h = 160, 18
                grad = np.tile(np.linspace(0, 255, bar_w, dtype=np.uint8), (bar_h,1))
                bar = colorize_edges(grad, color_mode=0, cmap_idx=state["EdgeCMap"],
                                     hue=0, sat=0, val_gain=state["EdgeValGain"], invert=state["EdgeInvert"])
                x0, y0 = 10, 10
                vis[y0:y0+bar_h, x0:x0+bar_w] = bar
                cv2.rectangle(vis, (x0, y0), (x0+bar_w-1, y0+bar_h-1), (255,255,255), 1)
                cv2.putText(vis, "CMap", (x0+bar_w+6, y0+14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1, cv2.LINE_AA)

            cv2.putText(vis, PAGE_TITLES[page], (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0,255,255), 2)
            cv2.imshow(WIN_MAIN, vis)

            prev_gray_flow = gr.copy()

        # -------------- keys --------------
        k = cv2.waitKey(1) & 0xFF
        if k == ord('q'): break
        if k == ord('p'): paused = not paused
        if k == ord('m'):
            state["MainAlpha"] = 0 if state["MainAlpha"] > 0 else 60
        if k == ord('r') and particles is not None:
            particles.reseed_anywhere()
        if k == ord('x') and particles is not None:
            particles.clear_bottom()
            if trail is not None: trail[:] = 0
        if k in (ord('['), ord(']'), ord('1'), ord('2'), ord('3')):
            all_names = ["Delay(fr)","Thresh","MinArea","ErodeItr","DilateItr","ErodeK","DilateK","BlurK","Mirror",
                         "EdgeMode","CannyT1","CannyT2","SobelK","LoGK","LoGTh",
                         "EdgeColorMode","EdgeCMap","EdgeHue","EdgeSat","EdgeValGain","EdgeInvert",
                         "Particles","Speed","PSize","Trail","ShowDots",
                         "EmitOnMotion","EmitRate","EmitJitter","EmitSpeed","EmitUseFlow",
                         "RainMode","RespawnTop%","Gravity","Bounce","Drag","Floor%","GroundFric","PushGain","PushThr",
                         "FlowStep","FlowLen","FlowThr","FlowAlpha","BloomK","BloomAlpha","EchoDecay","EchoAlpha",
                         "PartAlpha","DotAlpha","EdgeAlpha","MainAlpha","MaskCombined","SandMask","EdgesMask",
                         "PartColorMode","PartHue","PartSat","PartValGain"]
            read_controls(ctrl_win, all_names, state)
            if k == ord('['): page = (page - 1) % 3
            elif k == ord(']'): page = (page + 1) % 3
            elif k == ord('1'): page = 0
            elif k == ord('2'): page = 1
            elif k == ord('3'): page = 2
            ctrl_win = make_controls(page, state)

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    print("Keys: [ / ] page | 1/2/3 jump | p pause | q quit | m overlay | r reseed | x clear")
    main()
