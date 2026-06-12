import cv2
import mediapipe as mp
import numpy as np
import os
import joblib
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# CONFIG
FRAMES_PER_GESTURE = 80
DATASET_FILE = "dataset.csv"

# LABEL
label_map = {
    1: "PLAY",
    2: "PAUSE",
    3: "NEXT",
    4: "PREVIOUS",
    5: "VOLUME CONTROL",
    6: "MOUSE MODE",
    7: "SCROLL",
    8: "POINTER"
}

# TRAIN MODEL
def train_model():
    try:
        if not os.path.exists(DATASET_FILE):
            print("[!] dataset belum ada")
            return

        data = np.loadtxt(DATASET_FILE, delimiter=",")

        if len(data.shape) == 1:
            data = data.reshape(1, -1)

        X = data[:, :-1]
        y = data[:, -1].astype(int)

        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)

        model = KNeighborsClassifier(n_neighbors=5)
        model.fit(X_scaled, y)

        joblib.dump(model, "knn_model.pkl")
        joblib.dump(scaler, "scaler.pkl")

        print("\n[✔] TRAINING SELESAI")
        print("[✔] DATASET BERHASIL DISIMPAN")

    except Exception as e:
        print(f"[ERROR] {e}")


# SAVE DATASET
def save_dataset(buffer):
    if len(buffer) == 0:
        return

    file_exists = os.path.exists(DATASET_FILE)

    mode = "a" if file_exists else "w"

    with open(DATASET_FILE, mode) as f:
        np.savetxt(f, np.array(buffer), delimiter=",")

# MEDIAPIPE
mp_hands = mp.solutions.hands
hands = mp_hands.Hands(
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)
mp_draw = mp.solutions.drawing_utils

# CAMERA
cap = cv2.VideoCapture(0)

recording = False
current_label = None
frame_count = 0
buffer = []

print("\n===== DATASET CAPTURE READY =====")
print("Tekan 1–8 untuk mulai merekam gesture")
print("Setiap gesture direkam 80 frame.")

for k, v in label_map.items():
    print(f"{k} : {v}")

print("Tekan Q untuk keluar.")
print("=================================\n")

# LOOP
while True:
    ret, frame = cap.read()
    if not ret:
        break

    frame = cv2.flip(frame, 1)
    img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    result = hands.process(img_rgb)

    landmarks = None

    if result.multi_hand_landmarks:
        for hand in result.multi_hand_landmarks:

            lm_list = []
            for lm in hand.landmark:
                lm_list.extend([lm.x, lm.y, lm.z])

            if len(lm_list) == 63:
                landmarks = lm_list

            mp_draw.draw_landmarks(frame, hand, mp_hands.HAND_CONNECTIONS)

    # UI
    if recording:
        cv2.putText(
            frame,
            f"Gesture: {label_map[current_label]} ({frame_count}/{FRAMES_PER_GESTURE})",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2
        )
    else:
        cv2.putText(
            frame,
            "Tekan 1-8 untuk merekam gesture",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 0),
            2
        )

    # RECORD
    if recording and landmarks is not None:
        buffer.append(landmarks + [current_label])
        frame_count += 1

        if frame_count >= FRAMES_PER_GESTURE:
            save_dataset(buffer)

            buffer = []
            recording = False
            frame_count = 0

            print(f"[✔] Gesture {label_map[current_label]} selesai direkam")

    cv2.imshow("Dataset Capture", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    if key in [ord(str(i)) for i in range(1, 9)]:
        current_label = int(chr(key))
        recording = True
        frame_count = 0
        buffer = []

        print(f"[+] Rekam Gesture {label_map[current_label]}")

# END
cap.release()
cv2.destroyAllWindows()

train_model()