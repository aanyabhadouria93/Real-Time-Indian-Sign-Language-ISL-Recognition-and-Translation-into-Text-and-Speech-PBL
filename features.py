import cv2
import numpy as np
import mediapipe as mp
from pathlib import Path

mp_hands = mp.solutions.hands
mp_draw = mp.solutions.drawing_utils


def extract_hand_vector(frame_bgr, hands_detector):
    """Extract wrist-relative, scale-normalized 2-hand landmarks (126 dims)."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    res = hands_detector.process(rgb)
    left = np.zeros(63, dtype=np.float32)
    right = np.zeros(63, dtype=np.float32)
    detected = False

    if res.multi_hand_landmarks and res.multi_handedness:
        detected = True
        for lm, handed in zip(res.multi_hand_landmarks, res.multi_handedness):
            pts = np.array([[p.x, p.y, p.z] for p in lm.landmark], dtype=np.float32)
            pts = pts - pts[0]  # Wrist-relative
            scale = np.linalg.norm(pts[9]) + 1e-6
            vec = (pts / scale).flatten()
            if handed.classification[0].label == "Left":
                left = vec
            else:
                right = vec

    return np.concatenate([left, right]), detected, res


def video_to_sequence(video_path: Path, seq_len: int = 30, image_size: int = 224):
    """Read a local video file and return (seq_len, 252) landmark + motion sequence."""
    cap = cv2.VideoCapture(str(video_path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(frame, (image_size, image_size)))
    cap.release()
    if not frames:
        return None

    idxs = np.linspace(0, len(frames) - 1, seq_len).astype(int)
    sampled = [frames[i] for i in idxs]

    feats = []
    with mp_hands.Hands(
        static_image_mode=False,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as hands:
        for f in sampled:
            vec, _, _ = extract_hand_vector(f, hands)
            feats.append(vec)

    base_seq = np.stack(feats, axis=0)
    motion = np.zeros_like(base_seq)
    motion[1:] = base_seq[1:] - base_seq[:-1]
    return np.concatenate([base_seq, motion], axis=-1)
