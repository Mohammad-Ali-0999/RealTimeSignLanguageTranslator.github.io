import cv2
import numpy as np
from keras.models import load_model
import pyttsx3
import platform

# ----------------- Load model & labels -----------------
model = load_model("model/asl_model.h5")
labels = np.load("model/asl_labels.npy").tolist()

IMG_SIZE = 64
MIN_CONFIDENCE = 80.0  # minimum confidence for accepting a letter
sentence = ""          # final text sentence

# ----------------- Text-to-speech setup -----------------
try:
    # Windows par 'sapi5' generally best rehta hai
    if platform.system() == "Windows":
        engine = pyttsx3.init("sapi5")
    else:
        engine = pyttsx3.init()

    engine.setProperty("rate", 150)  # speaking speed thodi normal
except Exception as e:
    print("❌ Error initializing TTS engine:", e)
    engine = None

# ----------------- Face detector (to ignore face in ROI) -----------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ----------------- Camera start -----------------
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("❌ Camera not opened.")
    exit()

print("🎥 Starting camera...")
print("Controls:")
print("  C - Confirm current letter into sentence")
print("  B - Backspace last character")
print("  R - Reset sentence")
print("  S - Speak sentence (audio)")
print("  Q - Quit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Mirror effect (optional)
    frame = cv2.flip(frame, 1)

    # --------- Define bigger ROI (300x300 approx) ----------
    # You can adjust these numbers to move/resize box
    x1, y1 = 150, 50
    x2, y2 = 450, 350
    roi = frame[y1:y2, x1:x2]

    if roi.size == 0:
        cv2.putText(frame, "ROI error", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        cv2.imshow("ASL Translator", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        continue

    # --------- Dim the area outside ROI to focus user ---------
    overlay = frame.copy()
    dim_color = (0, 0, 0)
    cv2.rectangle(overlay, (0, 0), (frame.shape[1], frame.shape[0]), dim_color, -1)
    alpha = 0.6
    frame = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)

    # Draw ROI clear
    frame[y1:y2, x1:x2] = roi.copy()
    cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # --------- Hand presence check (skin + no-face) ---------
    # 1) Skin detection
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    lower_skin = np.array([0, 30, 60], dtype=np.uint8)
    upper_skin = np.array([20, 150, 255], dtype=np.uint8)
    skin_mask = cv2.inRange(hsv, lower_skin, upper_skin)
    skin_ratio = cv2.countNonZero(skin_mask) / float(skin_mask.size)

    # 2) Face detection in ROI
    gray_roi = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray_roi, 1.3, 5)
    face_in_roi = len(faces) > 0

    # Valid hand if there is some skin and no face
    valid_hand = (skin_ratio > 0.02) and (not face_in_roi)

    if not valid_hand:
        current_display_label = "No hand / invalid"
        current_confidence = 0.0
    else:
        # --------- Model prediction only on ROI (hand area) ---------
        img = cv2.resize(roi, (IMG_SIZE, IMG_SIZE))
        img = img.astype("float32") / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img, verbose=0)
        label_index = int(np.argmax(prediction))
        current_label = labels[label_index]
        current_confidence = float(np.max(prediction) * 100)
        current_display_label = current_label

    # --------- Draw text info on screen ---------
    # Current prediction
    cv2.putText(
        frame,
        f"Current: {current_display_label} ({current_confidence:.1f}%)",
        (x1, y1 - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 0),
        2
    )

    # Extra hint if face detected
    if face_in_roi:
        cv2.putText(
            frame,
            "Face in ROI - move only HAND inside box",
            (50, 380),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 0, 255),
            2
        )

    # Sentence at bottom
    cv2.putText(
        frame,
        f"Sentence: {sentence}",
        (50, 420),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    # Help text
    cv2.putText(
        frame,
        "C:Confirm  B:Backspace  R:Reset  S:Speak  Q:Quit",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )

    cv2.imshow("ASL Translator", frame)

    # --------- Keyboard controls ---------
    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    elif key == ord('c'):
        # Add current letter to sentence ONLY if:
        # - hand valid
        # - confidence high enough
        # - label meaningful
        if valid_hand and current_confidence >= MIN_CONFIDENCE:
            if current_display_label == "space":
                sentence += " "
            elif current_display_label == "del":
                if len(sentence) > 0:
                    sentence = sentence[:-1]
            elif current_display_label != "nothing":
                sentence += current_display_label
        else:
            print("⚠️ Ignored: low confidence or invalid hand.")

    elif key == ord('b'):
        if len(sentence) > 0:
            sentence = sentence[:-1]

    elif key == ord('r'):
        sentence = ""

    elif key == ord('s'):
        if sentence.strip() and engine is not None:
            try:
                print("🔊 Speaking:", sentence)
                engine.say(sentence)
                engine.runAndWait()
            except Exception as e:
                print("❌ TTS error while speaking:", e)
        else:
            print("ℹ️ No text to speak or TTS not initialized.")

cap.release()
cv2.destroyAllWindows()