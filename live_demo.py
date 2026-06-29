import math
import os
import struct
import subprocess
import wave

import cv2
import mediapipe as mp
from mediapipe.tasks.python import vision
from mediapipe.tasks.python.core.base_options import BaseOptions

MODEL_PATH = "hand_landmarker.task"
CHIME_PATH = "peace_chime.wav"
TEXT = "Foto Kita Blur"
FONT = cv2.FONT_HERSHEY_SIMPLEX
FONT_SCALE = 2
FONT_THICKNESS = 3
REVEAL_FRAMES = 15  # ~0.5s at 30fps to fully reveal the text


def finger_up(landmarks, tip_idx, mcp_idx):
    return landmarks[tip_idx].y < landmarks[mcp_idx].y


def is_peace_sign(hand_landmarks):
    return (
        finger_up(hand_landmarks, 8, 5)
        and finger_up(hand_landmarks, 12, 9)
        and not finger_up(hand_landmarks, 16, 13)
        and not finger_up(hand_landmarks, 20, 17)
    )


def apply_blur(image, strength=51):
    return cv2.GaussianBlur(image, (strength, strength), 0)


def draw_reveal_text(image, text, progress, color=(255, 255, 255)):
    visible = text[: round(len(text) * max(0.0, min(1.0, progress)))]
    (full_w, full_h), _ = cv2.getTextSize(text, FONT, FONT_SCALE, FONT_THICKNESS)
    h, w = image.shape[:2]
    x, y = (w - full_w) // 2, (h + full_h) // 2
    cv2.putText(image, visible, (x, y), FONT, FONT_SCALE, color, FONT_THICKNESS, cv2.LINE_AA)


def make_chime(path=CHIME_PATH, freqs=(880, 1320), duration=0.15, rate=44100, volume=0.3):
    if os.path.exists(path):
        return path
    with wave.open(path, "w") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        for freq in freqs:
            for i in range(int(duration * rate)):
                sample = volume * math.sin(2 * math.pi * freq * i / rate)
                f.writeframes(struct.pack("<h", int(sample * 32767)))
    return path


def play_sound(path=CHIME_PATH):
    # ponytail: macOS-only via afplay; swap for the `playsound` package on Windows/Linux
    subprocess.Popen(["afplay", path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def run_live(camera_index=0, blur_strength=51):
    make_chime()
    cap = cv2.VideoCapture(camera_index)
    detector = vision.HandLandmarker.create_from_options(
        vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=MODEL_PATH),
            num_hands=2,
            running_mode=vision.RunningMode.VIDEO,
        )
    )
    frame_timestamp_ms = 0
    frames_held = 0
    was_peace = False
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            result = detector.detect_for_video(mp_image, frame_timestamp_ms)
            frame_timestamp_ms += 1

            peace_detected = bool(result.hand_landmarks) and any(
                is_peace_sign(h) for h in result.hand_landmarks
            )

            frames_held = frames_held + 1 if peace_detected else 0
            if peace_detected and not was_peace:
                play_sound()  # edge-triggered: once per gesture, not every frame it's held
            was_peace = peace_detected

            output = apply_blur(frame, blur_strength) if peace_detected else frame
            if peace_detected:
                draw_reveal_text(output, TEXT, progress=frames_held / REVEAL_FRAMES)

            cv2.imshow("Peace -> Blur (press q to quit)", output)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.close()


if __name__ == "__main__":
    run_live()
