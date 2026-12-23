"""
Record your own local ISL word videos using your webcam.
Saves clips to dataset/raw/<word_name>/<timestamp>.mp4
Controls:
  SPACE = start/stop recording a clip
  Q     = quit
"""
import time
import cv2
from config import RAW_DATASET_DIR, CAMERA_INDEX, IMAGE_SIZE


def main():
    word = input("Enter ISL word label (e.g., Hello, Thanks, Yes): ").strip()
    if not word:
        print("Word label cannot be empty.")
        return

    out_dir = RAW_DATASET_DIR / word
    out_dir.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(CAMERA_INDEX)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open webcam at index {CAMERA_INDEX}.")

    recording = False
    writer = None
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    print("Press SPACE to start/stop recording | Q to quit.")

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.flip(frame, 1)
        display = frame.copy()
        status = "RECORDING" if recording else "IDLE (SPACE to record)"
        color = (0, 0, 255) if recording else (0, 255, 0)
        cv2.putText(display, f"Word: {word} | {status}", (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
        cv2.imshow("ISL Local Data Collector", display)

        if recording and writer is not None:
            writer.write(cv2.resize(frame, (IMAGE_SIZE, IMAGE_SIZE)))

        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            if not recording:
                clip_path = out_dir / f"{word}_{int(time.time() * 1000)}.mp4"
                writer = cv2.VideoWriter(str(clip_path), fourcc, 20.0, (IMAGE_SIZE, IMAGE_SIZE))
                recording = True
                print(f"Recording -> {clip_path}")
            else:
                recording = False
                writer.release()
                writer = None
                print("Saved clip.")
        elif key == ord("q"):
            break

    if writer is not None:
        writer.release()
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
