"""
Real-time local ISL recognition using OpenCV webcam, MediaPipe Hands,
Keras Bi-LSTM model, sentence buffering, and offline pyttsx3 speech.

Controls:
  A = manually add current stable word
  C = clear sentence buffer
  S = speak current sentence offline (pyttsx3)
  Q = quit
"""
import json
from collections import deque
import cv2
import numpy as np
import tensorflow as tf
import pyttsx3

from config import (
    MODEL_PATH,
    LABEL_MAP_PATH,
    SEQUENCE_LENGTH,
    CONFIDENCE_THRESHOLD,
    STABILITY_FRAMES,
    CAMERA_INDEX,
)
from features import mp_hands, mp_draw, extract_hand_vector


def speak_offline(text: str):
    if not text.strip():
        print("Sentence buffer is empty.")
        return
    try:
        engine = pyttsx3.init()
        engine.say(text)
        engine.runAndWait()
    except Exception as e:
        print(f"Offline TTS error: {e}")


def main():
    if not MODEL_PATH.exists() or not LABEL_MAP_PATH.exists():
        raise FileNotFoundError(
            "Trained model or label_map.json not found in models/. Run train_local.py first."
        )

    model = tf.keras.models.load_model(str(MODEL_PATH))
    class_names = json.loads(LABEL_MAP_PATH.read_text(encoding="utf-8"))

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {CAMERA_INDEX}.")

    seq_buffer = deque(maxlen=SEQUENCE_LENGTH)
    pred_history = deque(maxlen=STABILITY_FRAMES)
    sentence_words = []
    last_stable_word = ""
    current_pred = "-"
    current_conf = 0.0

    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            vec, detected, res = extract_hand_vector(frame, hands)

            if res.multi_hand_landmarks:
                for lm in res.multi_hand_landmarks:
                    mp_draw.draw_landmarks(frame, lm, mp_hands.HAND_CONNECTIONS)

            prev = seq_buffer[-1][:126] if len(seq_buffer) else np.zeros(126, dtype=np.float32)
            motion = vec - prev if len(seq_buffer) else np.zeros(126, dtype=np.float32)
            seq_buffer.append(np.concatenate([vec, motion]))

            if len(seq_buffer) == SEQUENCE_LENGTH:
                arr = np.expand_dims(np.stack(seq_buffer, axis=0), axis=0)
                probs = model.predict(arr, verbose=0)[0]
                idx = int(np.argmax(probs))
                current_conf = float(probs[idx])
                current_pred = class_names[idx]

                if current_conf >= CONFIDENCE_THRESHOLD:
                    pred_history.append(current_pred)
                    if (
                        len(pred_history) == STABILITY_FRAMES
                        and len(set(pred_history)) == 1
                        and current_pred != last_stable_word
                    ):
                        last_stable_word = current_pred
                        sentence_words.append(current_pred)

            # Dark HUD overlay
            cv2.rectangle(frame, (0, 0), (frame.shape[1], 105), (15, 23, 42), -1)
            status = "Hand Detected" if detected else "No Hand"
            cv2.putText(frame, f"Status: {status}", (15, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (56, 189, 248), 2)
            cv2.putText(
                frame,
                f"Sign: {current_pred} ({current_conf * 100:.1f}%)",
                (15, 58),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.75,
                (34, 197, 94),
                2,
            )
            sentence_text = " ".join(sentence_words)
            cv2.putText(frame, f"Text: {sentence_text}", (15, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (226, 232, 240), 2)

            cv2.imshow("ISL Real-Time Local Translator (A=Add | C=Clear | S=Speak | Q=Quit)", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("c"):
                sentence_words.clear()
                pred_history.clear()
                last_stable_word = ""
            elif key == ord("a"):
                if last_stable_word and (not sentence_words or sentence_words[-1] != last_stable_word):
                    sentence_words.append(last_stable_word)
            elif key == ord("s"):
                speak_offline(" ".join(sentence_words))

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
