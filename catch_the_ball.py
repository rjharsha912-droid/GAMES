import cv2
import numpy as np
import random

# ── Window / game constants ──────────────────────────────────────────────────
WIDTH, HEIGHT = 600, 600
BALL_RADIUS    = 12
PADDLE_W, PADDLE_H = 100, 12
FPS            = 60

# ── Colours (BGR) ────────────────────────────────────────────────────────────
C_BG      = (15,  15,  30)
C_BALL    = (0,   80,  255)
C_PADDLE  = (0,   220, 120)
C_TEXT    = (255, 255, 255)
C_LIVES   = (60,  60,  255)
C_SCORE   = (60,  220, 255)
C_TRAIL   = (0,   40,  120)

# ── State ────────────────────────────────────────────────────────────────────
score         = 0
lives         = 3
paddle_x      = WIDTH // 2 - PADDLE_W // 2
ball_trail    = []
game_over     = False
high_score    = 0

def new_ball(level: int) -> tuple[list, list]:
    speed = random.uniform(3 + level * 0.4, 6 + level * 0.6)
    x     = random.randint(BALL_RADIUS, WIDTH - BALL_RADIUS)
    return [x, 0], [0, speed]

level = 0
ball_pos, ball_vel = new_ball(level)

# ── Mouse callback ───────────────────────────────────────────────────────────
def on_mouse(event, x, y, flags, param):
    global paddle_x
    paddle_x = max(0, min(x - PADDLE_W // 2, WIDTH - PADDLE_W))

cv2.namedWindow("Catch the Ball")
cv2.setMouseCallback("Catch the Ball", on_mouse)

clock_delay = max(1, 1000 // FPS)

# ── Main loop ────────────────────────────────────────────────────────────────
while True:
    frame = np.full((HEIGHT, WIDTH, 3), C_BG, dtype=np.uint8)

    if not game_over:
        # ── Physics ──────────────────────────────────────────────────────────
        ball_pos[1] += ball_vel[1]

        # Trail
        ball_trail.append(tuple(ball_pos))
        if len(ball_trail) > 12:
            ball_trail.pop(0)

        paddle_y = HEIGHT - 40

        # ── Collision: paddle ─────────────────────────────────────────────────
        bx, by = int(ball_pos[0]), int(ball_pos[1])
        if (paddle_y - BALL_RADIUS <= by + BALL_RADIUS <= paddle_y + PADDLE_H and
                paddle_x <= bx <= paddle_x + PADDLE_W):
            score += 1
            level  = score // 5          # level up every 5 catches
            ball_pos, ball_vel = new_ball(level)
            ball_trail.clear()

        # ── Missed ball ───────────────────────────────────────────────────────
        elif ball_pos[1] > HEIGHT + BALL_RADIUS:
            lives -= 1
            ball_pos, ball_vel = new_ball(level)
            ball_trail.clear()
            if lives <= 0:
                game_over  = True
                high_score = max(high_score, score)

        # ── Draw trail ────────────────────────────────────────────────────────
        for i, (tx, ty) in enumerate(ball_trail):
            alpha = int(60 * (i + 1) / len(ball_trail))
            cv2.circle(frame, (int(tx), int(ty)), BALL_RADIUS - 3, C_TRAIL, -1)

        # ── Draw ball ─────────────────────────────────────────────────────────
        cv2.circle(frame, (bx, by), BALL_RADIUS, C_BALL, -1)
        # shine
        cv2.circle(frame, (bx - 3, by - 3), 4, (100, 150, 255), -1)

        # ── Draw paddle ───────────────────────────────────────────────────────
        px = paddle_x
        cv2.rectangle(frame,
                      (px, paddle_y),
                      (px + PADDLE_W, paddle_y + PADDLE_H),
                      C_PADDLE, -1)
        cv2.rectangle(frame,
                      (px, paddle_y),
                      (px + PADDLE_W, paddle_y + PADDLE_H),
                      (255, 255, 255), 1)

        # ── HUD ───────────────────────────────────────────────────────────────
        cv2.putText(frame, f"Score: {score}", (12, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, C_SCORE, 2)
        cv2.putText(frame, f"Level: {level + 1}", (12, 65),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, C_TEXT, 1)
        lives_text = "Lives: " + "♥ " * lives
        cv2.putText(frame, f"Lives: {'| ' * lives}", (WIDTH - 160, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, C_LIVES, 2)

    else:
        # ── Game Over screen ──────────────────────────────────────────────────
        cv2.putText(frame, "GAME OVER", (120, 200),
                    cv2.FONT_HERSHEY_DUPLEX, 1.8, (0, 60, 255), 3)
        cv2.putText(frame, f"Score : {score}", (200, 270),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, C_SCORE, 2)
        cv2.putText(frame, f"Best  : {high_score}", (200, 315),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 220, 120), 2)
        cv2.putText(frame, "Press R to restart", (160, 390),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, C_TEXT, 1)
        cv2.putText(frame, "Press Q to quit", (185, 430),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, C_TEXT, 1)

    cv2.imshow("Catch the Ball", frame)

    key = cv2.waitKey(clock_delay) & 0xFF
    if key == ord('q'):
        break
    if key == ord('r') and game_over:
        score, lives, level = 0, 3, 0
        ball_pos, ball_vel  = new_ball(0)
        ball_trail.clear()
        game_over = False

cv2.destroyAllWindows()