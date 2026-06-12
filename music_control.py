import statistics
import time
import warnings

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pyautogui
from auto_skip_ads import start_auto_skip

warnings.filterwarnings("ignore")

# KONFIGURASI
WINDOW_SIZE = 7
THRESHOLD = 2.5
HOLD_TIME = 0.5

# AUTO SKIP ADS
start_auto_skip()

# LOAD MODEL KNN & SCALER
knn = joblib.load("knn_model.pkl")
scaler = joblib.load("scaler.pkl")

# MEDIAPIPE
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1, min_detection_confidence=0.7, min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# KAMERA
cap = cv2.VideoCapture(0)

# LOAD ICON
play_icon = cv2.imread("icons/play.png", cv2.IMREAD_UNCHANGED)
pause_icon = cv2.imread("icons/pause.png", cv2.IMREAD_UNCHANGED)
next_icon = cv2.imread("icons/next.png", cv2.IMREAD_UNCHANGED)
previous_icon = cv2.imread("icons/previous.png", cv2.IMREAD_UNCHANGED)

# VARIABEL SISTEM
pred_window = []
stable_start_time = None
last_action_time = 0
is_playing = True
current_mode = "MUSIC"
screen_w, screen_h = pyautogui.size()
last_y = None
last_cursor_x = None
last_cursor_y = None
cursor_stop_time = None


# OVERLAY PNG
def overlay_png(background, overlay, x, y):
    if overlay is None:
        return

    h, w = overlay.shape[:2]

    if (
        x < 0
        or y < 0
        or x + w > background.shape[1]
        or y + h > background.shape[0]
    ):
        return

    if overlay.shape[2] == 4:
        alpha = overlay[:, :, 3] / 255.0

        for c in range(3):
            background[y : y + h, x : x + w, c] = (
                alpha * overlay[:, :, c]
                + (1 - alpha) * background[y : y + h, x : x + w, c]
            )


# LOOP UTAMA
gesture_volume = 50
PINCH_THRESHOLD = 0.05
last_gesture_volume = 50
hold_duration = 0
now = time.time()

while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)
    final_pred = None
    icon = None

    if result.multi_hand_landmarks:
        for hand_lms in result.multi_hand_landmarks:
            lm_list = []
            for lm in hand_lms.landmark:
                lm_list.extend([lm.x, lm.y, lm.z])

            mp_draw.draw_landmarks(
                frame, hand_lms, mp_hands.HAND_CONNECTIONS
            )

            thumb_tip = hand_lms.landmark[4]
            index_tip = hand_lms.landmark[8]

            distance_finger = np.sqrt(
                (thumb_tip.x - index_tip.x) ** 2
                + (thumb_tip.y - index_tip.y) ** 2
            )

            if len(lm_list) == 63:
                lm_scaled = scaler.transform([lm_list])
                pred = knn.predict(lm_scaled)[0]
                distance, _ = knn.kneighbors(lm_scaled)
                avg_distance = np.mean(distance)

                if avg_distance < THRESHOLD:
                    pred_window.append(pred)

                    if len(pred_window) > WINDOW_SIZE:
                        pred_window.pop(0)

                    try:
                        final_pred = statistics.mode(pred_window)
                    except:
                        final_pred = None
                else:
                    pred_window.clear()
                    final_pred = None

        # VOLUME CONTROL REALTIME
        if final_pred == 5:
            is_volume_control = distance_finger < PINCH_THRESHOLD
            # Translasi Horizontal (Sumbu X)
            if is_volume_control:
                current_x = (thumb_tip.x + index_tip.x) / 2
                gesture_volume = int(current_x * 100)
                gesture_volume = max(0, min(gesture_volume, 100))

        delta = gesture_volume - last_gesture_volume

        if delta >= 5:
            pyautogui.press("volumeup")
            last_gesture_volume = gesture_volume
        elif delta <= -5:
            pyautogui.press("volumedown")
            last_gesture_volume = gesture_volume

        now = time.time()

        if final_pred is not None:
            if stable_start_time is None:
                stable_start_time = now
            hold_duration = now - stable_start_time
        else:
            stable_start_time = None
            hold_duration = 0

    if current_mode == "MUSIC":
        if (
            final_pred is not None
            and hold_duration >= HOLD_TIME
            and (now - last_action_time) >= 1.0
        ):
            if final_pred == 1:
                if not is_playing:
                    pyautogui.press("playpause")
                    is_playing = True
                    last_action_time = now

            elif final_pred == 2:
                if is_playing:
                    pyautogui.press("playpause")
                    is_playing = False
                    last_action_time = now

            elif final_pred == 3:
                pyautogui.press("nexttrack")
                is_playing = True
                last_action_time = now

            elif final_pred == 4:
                pyautogui.press("prevtrack")
                is_playing = True
                last_action_time = now

            elif final_pred == 6:
                # Berpindah ke mode Mouse
                current_mode = "MOUSE"

                last_y = None
                last_cursor_x = None
                last_cursor_y = None
                cursor_stop_time = None

                pred_window.clear()
                stable_start_time = None

                time.sleep(0.5)

    elif current_mode == "MOUSE":

        # GESTURE 7 = SCROLL
        if final_pred == 7:
            current_y = index_tip.y
            # TRANSLASI VERTIKAL (Sumbu Y)
            if last_y is not None:
                delta_y = current_y - last_y

                if delta_y < -0.02:
                    pyautogui.scroll(100)
                elif delta_y > 0.02:
                    pyautogui.scroll(-100)

            last_y = current_y

        # GESTURE 8 = POINTER
        elif final_pred == 8:
            # TRANSLASI 2 DIMENSI (Koordinat)
            mouse_x = int(index_tip.x * screen_w)
            mouse_y = int(index_tip.y * screen_h)

            smooth_x = int(
                0.7 * mouse_x +
                0.3 * pyautogui.position().x
            )

            smooth_y = int(
                0.7 * mouse_y +
                0.3 * pyautogui.position().y
            )

            pyautogui.moveTo(
                smooth_x,
                smooth_y,
                duration=0
            )

            if last_cursor_x is not None and last_cursor_y is not None:
                move_distance = np.sqrt(
                    (mouse_x - last_cursor_x) ** 2
                    + (mouse_y - last_cursor_y) ** 2
                )

                if move_distance < 10:
                    if cursor_stop_time is None:
                        cursor_stop_time = time.time()
                    elif time.time() - cursor_stop_time >= 1.5:
                        pyautogui.click()
                        current_mode = "MUSIC"
                        pred_window.clear()
                        stable_start_time = None
                        cursor_stop_time = None
                        time.sleep(0.5)
                else:
                    cursor_stop_time = None

            last_cursor_x = mouse_x
            last_cursor_y = mouse_y

    # ICON MUSIC CONTROL
    if final_pred is None:
        icon = None
    if current_mode == "MUSIC":

        if final_pred == 1:
            icon = play_icon
        elif final_pred == 2:
            icon = pause_icon
        elif final_pred == 3:
            icon = next_icon
        elif final_pred == 4:
            icon = previous_icon

        if icon is not None:
            icon = cv2.resize(icon, (120, 120))
            h_icon, w_icon = icon.shape[:2]

            # PLAY & PAUSE tengah
            if final_pred in [1, 2]:
                x = (frame.shape[1] - w_icon) // 2
            # NEXT kanan
            elif final_pred == 3:
                x = frame.shape[1] - w_icon - 50
            # PREVIOUS kiri
            elif final_pred == 4:
                x = 50

            y = (frame.shape[0] - h_icon) // 2
            overlay_png(frame, icon, x, y)

        # UKURAN FRAME
        h, w = frame.shape[:2]

        # VOLUME BAR
        if current_mode == "MUSIC" and final_pred == 5:
            cv2.rectangle(
                frame, (20, h - 45), (320, h - 15), (255, 255, 255), 2
            )
            # VISUALISASI TRANSLASI
            filled_width = int(gesture_volume * 3)
            cv2.rectangle(
                frame,
                (20, h - 45),
                (20 + filled_width, h - 15),
                (0, 255, 0),
                -1,
            )
            cv2.putText(
                frame,
                f"{gesture_volume}%",
                (330, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

    cv2.putText(
        frame,
        f"MODE : {current_mode}",
        (20,40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255,255,0),
        2
    )

    cv2.putText(
        frame,
        f"PRED : {final_pred}",
        (20,80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0,255,0),
        2
    )

    cv2.imshow("Gesture Music Control", frame)

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break

# CLEANUP
cap.release()
cv2.destroyAllWindows()