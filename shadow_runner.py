"""
╔══════════════════════════════════════════════════════╗
║            SHADOW RUNNER - Gesture Game              ║
║                                                      ║
║  GESTURES (show hand to webcam):                     ║
║  ☝  Index finger up   →  JUMP                       ║
║  ✊  Fist / all down   →  DUCK / SLIDE               ║
║  ✋  Open hand         →  RUN (normal)               ║
║                                                      ║
║  Press Q to quit   |   R to restart                  ║
╚══════════════════════════════════════════════════════╝

Install deps:
    pip install opencv-python mediapipe numpy
"""

import cv2
import numpy as np
import random
import time
import os
import sys
import urllib.request

# ─── Auto-download hand landmarker model ──────────────────────────────────────
MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")
MODEL_URL  = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task"

if not os.path.exists(MODEL_PATH):
    print("[INFO] Downloading hand_landmarker.task (~20 MB) on first run...")
    try:
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("[INFO] Model downloaded successfully.")
    except Exception as e:
        print(f"[ERROR] Could not download model: {e}")
        print(f"  Please download manually from:\n  {MODEL_URL}")
        print(f"  And place it next to this script as: hand_landmarker.task")
        sys.exit(1)

# ─── MediaPipe new API (0.10.x) ───────────────────────────────────────────────
import mediapipe as mp
from mediapipe.tasks.python               import vision as mp_vision
from mediapipe.tasks.python.core          import base_options as mp_base
from mediapipe.tasks.python.vision.core.vision_task_running_mode import VisionTaskRunningMode

# ───────────────────────── constants ─────────────────────────────────────────
W, H          = 900, 500
CAM_W, CAM_H  = 280, 210
GROUND_Y      = H - 80

CHAR_X        = 130
CHAR_W        = 36
CHAR_H        = 64
CHAR_DUCK_H   = 34
JUMP_VELOCITY = -18
GRAVITY       = 0.8

SKY_TOP    = np.array([40,  20,  10],  dtype=np.float32)
SKY_BOT    = np.array([80,  50,  20],  dtype=np.float32)
C_GROUND   = (30,  110, 30)
C_CHAR_RUN = (60,  200, 255)
C_CHAR_DUCK= (30,  150, 220)
C_OBSTACLE = (30,  30,  220)
C_COIN     = (0,   215, 255)
C_TEXT     = (255, 255, 255)
C_SCORE    = (60,  220, 255)

# ─── Gesture detection ────────────────────────────────────────────────────────
_hand_options = mp_vision.HandLandmarkerOptions(
    base_options=mp_base.BaseOptions(model_asset_path=MODEL_PATH),
    running_mode=VisionTaskRunningMode.IMAGE,
    num_hands=1,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.5,
)
hand_landmarker = mp_vision.HandLandmarker.create_from_options(_hand_options)

def classify_gesture(frame_bgr):
    """Run hand landmark detection on a BGR frame and return gesture string."""
    rgb  = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
    result = hand_landmarker.detect(mp_img)

    if not result.hand_landmarks:
        return "NONE", None

    lm = result.hand_landmarks[0]   # list of NormalizedLandmark

    def y(idx): return lm[idx].y
    def x(idx): return lm[idx].x

    # finger up: tip y < pip y  (y increases downward in image space)
    index_up  = y(8)  < y(6)
    middle_up = y(12) < y(10)
    ring_up   = y(16) < y(14)
    pinky_up  = y(20) < y(18)

    fingers_up = sum([index_up, middle_up, ring_up, pinky_up])

    if index_up and not middle_up and not ring_up and not pinky_up:
        return "JUMP", lm
    if not index_up and not middle_up and not ring_up and not pinky_up:
        return "DUCK", lm
    if fingers_up >= 3:
        return "RUN", lm
    return "RUN", lm


def draw_landmarks_on(frame_bgr, lm, flip=True):
    """Draw hand skeleton on a frame (for webcam pip)."""
    if lm is None:
        return
    h, w = frame_bgr.shape[:2]
    connections = [
        (0,1),(1,2),(2,3),(3,4),
        (0,5),(5,6),(6,7),(7,8),
        (0,9),(9,10),(10,11),(11,12),
        (0,13),(13,14),(14,15),(15,16),
        (0,17),(17,18),(18,19),(19,20),
        (5,9),(9,13),(13,17),
    ]
    pts = []
    for p in lm:
        px = int((1 - p.x) * w) if flip else int(p.x * w)
        py = int(p.y * h)
        pts.append((px, py))
    for a, b in connections:
        cv2.line(frame_bgr, pts[a], pts[b], (100, 255, 100), 1)
    for px, py in pts:
        cv2.circle(frame_bgr, (px, py), 3, (0, 200, 255), -1)


# ─── Background helpers ───────────────────────────────────────────────────────
def draw_gradient_bg(frame):
    for y in range(H):
        t = y / H
        c = (SKY_TOP + (SKY_BOT - SKY_TOP) * t).astype(np.uint8)
        frame[y, :] = c

stars = [(random.randint(0, W), random.randint(0, GROUND_Y - 60),
          random.randint(1, 3)) for _ in range(80)]

def draw_stars(frame, offset):
    for sx, sy, sr in stars:
        x = (sx - offset // 4) % W
        cv2.circle(frame, (x, sy), sr, (220, 220, 180), -1)

def draw_mountains(frame, offset):
    pts_base = [(i * 120, GROUND_Y - 120 - (i * 97 % 60)) for i in range(-1, W // 120 + 2)]
    for i in range(len(pts_base) - 1):
        ax = (pts_base[i][0]   + (offset // 3)) % W
        bx = (pts_base[i+1][0] + (offset // 3)) % W
        ay, by = pts_base[i][1], pts_base[i+1][1]
        tri = np.array([[ax, GROUND_Y], [bx, GROUND_Y], [(ax+bx)//2, min(ay,by)]])
        cv2.fillPoly(frame, [tri], (50, 60, 40))

_ground_marks = [random.randint(0, W) for _ in range(15)]

def draw_ground(frame, offset):
    cv2.rectangle(frame, (0, GROUND_Y), (W, H), C_GROUND, -1)
    cv2.line(frame, (0, GROUND_Y), (W, GROUND_Y), (50, 160, 50), 2)
    for lx in _ground_marks:
        x = (lx - offset) % W
        cv2.line(frame, (x, GROUND_Y+5), (x+20, GROUND_Y+5), (20,80,20), 1)


# ─── Rounded rect helper ──────────────────────────────────────────────────────
def draw_rrect(img, x1, y1, x2, y2, color, r=7):
    cv2.rectangle(img, (x1+r, y1),   (x2-r, y2),   color, -1)
    cv2.rectangle(img, (x1,   y1+r), (x2,   y2-r), color, -1)
    for cx, cy in [(x1+r,y1+r),(x2-r,y1+r),(x1+r,y2-r),(x2-r,y2-r)]:
        cv2.circle(img, (cx, cy), r, color, -1)


# ─── Character ────────────────────────────────────────────────────────────────
class Character:
    def __init__(self):
        self.y = GROUND_Y - CHAR_H
        self.vy = 0.0
        self.jumping = False
        self.ducking = False
        self.jump_count = 0
        self.anim_t = 0
        self.trail = []

    @property
    def h(self):
        return CHAR_DUCK_H if self.ducking else CHAR_H

    @property
    def rect(self):
        return (CHAR_X, int(self.y), CHAR_X + CHAR_W, int(self.y) + self.h)

    def apply_gesture(self, gesture):
        if gesture == "JUMP" and self.jump_count < 2:
            self.vy = JUMP_VELOCITY * (0.85 if self.jump_count else 1.0)
            self.jumping = True
            self.ducking = False
            self.jump_count += 1
        elif gesture == "DUCK" and not self.jumping:
            self.ducking = True
        else:
            self.ducking = False

    def update(self):
        self.vy += GRAVITY
        self.y  += self.vy
        ground = GROUND_Y - self.h
        if self.y >= ground:
            self.y = ground
            self.vy = 0.0
            self.jumping = False
            self.jump_count = 0
        self.trail.append((CHAR_X + CHAR_W//2, int(self.y + self.h//2)))
        if len(self.trail) > 8:
            self.trail.pop(0)
        self.anim_t += 1

    def draw(self, frame):
        x1, y1, x2, y2 = self.rect
        color = C_CHAR_DUCK if self.ducking else C_CHAR_RUN
        for i, (tx, ty) in enumerate(self.trail):
            cv2.circle(frame, (tx, ty), 4, color, -1)
        draw_rrect(frame, x1, y1, x2, y2, color)
        if not self.ducking:
            hx, hy = CHAR_X + CHAR_W//2, y1 - 14
            cv2.circle(frame, (hx, hy), 14, color, -1)
            cv2.circle(frame, (hx+5, hy-3), 3, (255,255,255), -1)
            cv2.circle(frame, (hx+5, hy-3), 1, (0,0,0), -1)
            t = self.anim_t
            if not self.jumping:
                cv2.line(frame, (x1+8, y2), (x1+8, y2+int(6*np.sin(t*.25))), color, 4)
                cv2.line(frame, (x2-8, y2), (x2-8, y2+int(6*np.sin(t*.25+np.pi))), color, 4)
        else:
            cv2.circle(frame, (x2+4, y1+8), 4, (255,255,255), -1)
            cv2.circle(frame, (x2+4, y1+8), 2, (0,0,0), -1)


# ─── Obstacle ─────────────────────────────────────────────────────────────────
class Obstacle:
    def __init__(self, speed):
        self.kind  = random.choice(["cactus","cactus","bird","wall"])
        self.speed = speed
        if self.kind == "cactus":
            self.w, self.h = 28, random.randint(40, 70)
            self.x = W + 20
            self.y = GROUND_Y - self.h
        elif self.kind == "bird":
            self.w, self.h = 40, 24
            self.x = W + 20
            self.y = GROUND_Y - CHAR_H - random.randint(20, 80)
        else:
            self.w = 20
            self.h = random.randint(30, 55)
            self.x = W + 20
            self.y = GROUND_Y - self.h

    @property
    def rect(self):
        return (int(self.x), int(self.y), int(self.x)+self.w, int(self.y)+self.h)

    def update(self, speed):
        self.x -= speed

    def draw(self, frame):
        x1,y1,x2,y2 = self.rect
        if self.kind == "cactus":
            cv2.rectangle(frame,(x1,y1),(x2,y2),C_OBSTACLE,-1)
            cv2.rectangle(frame,(x1-8,y1+10),(x1,y1+25),C_OBSTACLE,-1)
            cv2.rectangle(frame,(x2,y1+14),(x2+8,y1+28),C_OBSTACLE,-1)
        elif self.kind == "bird":
            cv2.ellipse(frame,((x1+x2)//2,(y1+y2)//2),(self.w//2,self.h//2),0,0,360,(180,80,80),-1)
            cv2.line(frame,(x1,(y1+y2)//2),((x1+x2)//2,y1-8),(180,80,80),3)
            cv2.line(frame,((x1+x2)//2,y1-8),(x2,(y1+y2)//2),(180,80,80),3)
        else:
            draw_rrect(frame,x1,y1,x2,y2,C_OBSTACLE,r=4)


class Coin:
    def __init__(self):
        self.x = W + random.randint(0, 200)
        self.y = GROUND_Y - random.randint(40, 160)
        self.r = 10

    @property
    def rect(self):
        return (self.x-self.r, self.y-self.r, self.x+self.r, self.y+self.r)

    def draw(self, frame):
        cv2.circle(frame,(int(self.x),int(self.y)),self.r,C_COIN,-1)
        cv2.circle(frame,(int(self.x),int(self.y)),self.r,(255,255,200),1)


def rects_overlap(r1, r2):
    return r1[0]<r2[2] and r1[2]>r2[0] and r1[1]<r2[3] and r1[3]>r2[1]


# ─── HUD ──────────────────────────────────────────────────────────────────────
def draw_hud(frame, score, best, gesture, lives):
    cv2.rectangle(frame,(0,0),(W,44),(0,0,0),-1)
    cv2.putText(frame,f"SCORE  {score:05d}",(16,30),cv2.FONT_HERSHEY_DUPLEX,0.75,C_SCORE,2)
    cv2.putText(frame,f"BEST  {best:05d}",(260,30),cv2.FONT_HERSHEY_DUPLEX,0.75,(180,180,180),1)
    g_col = {"JUMP":(80,255,120),"DUCK":(80,200,255),"RUN":(200,255,80),"NONE":(100,100,100)}
    g_lbl = {"JUMP":"[1] JUMP","DUCK":"[.] DUCK","RUN":"[5] RUN","NONE":"--- ---"}
    cv2.putText(frame,g_lbl.get(gesture,"?"),(W//2-60,30),cv2.FONT_HERSHEY_SIMPLEX,0.65,g_col.get(gesture,C_TEXT),2)
    for i in range(lives):
        cv2.circle(frame,(W-32-i*28,22),10,(60,60,255),-1)


def draw_cam_pip(frame, cam_bgr):
    if cam_bgr is None:
        return
    small = cv2.resize(cam_bgr,(CAM_W,CAM_H))
    small = cv2.flip(small,1)
    x0,y0 = W-CAM_W-10, H-CAM_H-10
    frame[y0:y0+CAM_H, x0:x0+CAM_W] = small
    cv2.rectangle(frame,(x0-2,y0-2),(x0+CAM_W+2,y0+CAM_H+2),(200,200,200),2)
    cv2.putText(frame,"YOU",(x0+4,y0+16),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,255,255),1)


def draw_start_screen(frame):
    draw_gradient_bg(frame); draw_stars(frame,0); draw_mountains(frame,0); draw_ground(frame,0)
    ov=frame.copy(); cv2.rectangle(ov,(W//2-270,H//2-145),(W//2+270,H//2+145),(0,0,0),-1)
    cv2.addWeighted(ov,0.65,frame,0.35,0,frame)
    cv2.putText(frame,"SHADOW  RUNNER",(W//2-210,H//2-80),cv2.FONT_HERSHEY_DUPLEX,1.3,C_SCORE,3)
    for i,(txt,col) in enumerate([
        ("  Index up  ->  JUMP",(80,255,120)),
        ("  Fist      ->  DUCK",(80,200,255)),
        ("  Open hand ->  RUN", (200,255,80)),
    ]):
        cv2.putText(frame,txt,(W//2-150,H//2-20+i*34),cv2.FONT_HERSHEY_SIMPLEX,0.65,col,1)
    cv2.putText(frame,"Press SPACE to begin  |  Q to quit",(W//2-190,H//2+120),cv2.FONT_HERSHEY_SIMPLEX,0.55,(180,180,180),1)


def draw_dead_screen(frame, score, best):
    ov=frame.copy(); cv2.rectangle(ov,(W//2-260,H//2-140),(W//2+260,H//2+140),(0,0,0),-1)
    cv2.addWeighted(ov,0.75,frame,0.25,0,frame)
    cv2.putText(frame,"GAME  OVER",(W//2-160,H//2-80),cv2.FONT_HERSHEY_DUPLEX,1.4,(40,40,255),3)
    cv2.putText(frame,f"Score : {score:05d}",(W//2-140,H//2-20),cv2.FONT_HERSHEY_SIMPLEX,0.85,C_SCORE,2)
    cv2.putText(frame,f"Best  : {best:05d}",(W//2-140,H//2+25),cv2.FONT_HERSHEY_SIMPLEX,0.85,(80,255,120),2)
    cv2.putText(frame,"R = restart   Q = quit",(W//2-150,H//2+85),cv2.FONT_HERSHEY_SIMPLEX,0.65,C_TEXT,1)


# ─── Main ─────────────────────────────────────────────────────────────────────
def reset():
    return {
        "char": Character(),
        "obstacles": [],
        "coins": [],
        "score": 0,
        "lives": 3,
        "speed": 5.0,
        "bg_offset": 0,
        "last_obs": time.time(),
        "last_coin": time.time(),
    }

def main():
    cap = cv2.VideoCapture(0)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    cv2.namedWindow("Shadow Runner", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Shadow Runner", W, H)

    state = "START"
    best  = 0
    g     = reset()
    gesture = "NONE"
    cam_pip = None
    lm_data = None

    while True:
        ret, raw = cap.read()
        if ret:
            gesture, lm_data = classify_gesture(raw)
            cam_pip = raw.copy()
            if lm_data:
                draw_landmarks_on(cam_pip, lm_data, flip=True)

        frame = np.zeros((H, W, 3), dtype=np.uint8)

        # ── START ─────────────────────────────────────────────────────────────
        if state == "START":
            draw_start_screen(frame)
            draw_cam_pip(frame, cam_pip)
            key = cv2.waitKey(1) & 0xFF
            if key == ord(' ') or gesture in ("RUN","JUMP"):
                state = "PLAY"
                g = reset()
            elif key == ord('q'):
                break

        # ── PLAY ──────────────────────────────────────────────────────────────
        elif state == "PLAY":
            draw_gradient_bg(frame)
            draw_stars(frame, g["bg_offset"])
            draw_mountains(frame, g["bg_offset"])
            draw_ground(frame, g["bg_offset"])

            g["bg_offset"] += int(g["speed"])
            g["score"]     += 1
            g["speed"]      = 5.0 + g["score"] * 0.003

            now = time.time()
            # spawn obstacle
            gap = max(0.8, 2.5 - g["score"] * 0.001)
            if now - g["last_obs"] > gap:
                g["obstacles"].append(Obstacle(g["speed"]))
                g["last_obs"] = now
            # spawn coin
            if now - g["last_coin"] > 1.8:
                g["coins"].append(Coin())
                g["last_coin"] = now

            g["char"].apply_gesture(gesture)
            g["char"].update()

            hit = False
            for obs in g["obstacles"][:]:
                obs.update(g["speed"])
                obs.draw(frame)
                if obs.x + obs.w < 0:
                    g["obstacles"].remove(obs)
                elif rects_overlap(g["char"].rect, obs.rect):
                    g["lives"] -= 1
                    g["obstacles"].remove(obs)
                    if g["lives"] <= 0:
                        best  = max(best, g["score"])
                        state = "DEAD"
                    hit = True
                    break

            for coin in g["coins"][:]:
                coin.x -= g["speed"]
                coin.draw(frame)
                if coin.x + coin.r < 0:
                    g["coins"].remove(coin)
                elif rects_overlap(g["char"].rect, coin.rect):
                    g["score"] += 50
                    g["coins"].remove(coin)

            g["char"].draw(frame)
            draw_hud(frame, g["score"], best, gesture, g["lives"])
            draw_cam_pip(frame, cam_pip)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break

        # ── DEAD ──────────────────────────────────────────────────────────────
        elif state == "DEAD":
            draw_gradient_bg(frame)
            draw_stars(frame, g["bg_offset"])
            draw_mountains(frame, g["bg_offset"])
            draw_ground(frame, g["bg_offset"])
            for obs in g["obstacles"]: obs.draw(frame)
            g["char"].draw(frame)
            draw_dead_screen(frame, g["score"], best)
            draw_cam_pip(frame, cam_pip)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('r'):
                state = "PLAY"
                g = reset()
            elif key == ord('q'):
                break

        cv2.imshow("Shadow Runner", frame)

    cap.release()
    cv2.destroyAllWindows()
    hand_landmarker.close()

if __name__ == "__main__":
    main()