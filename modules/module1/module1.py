#!/usr/bin/env python3
"""
modules/module1/module1.py
Module 1 — Context Detector (Noise + Light)

Capabilities:
- Noise classification (LOW / MEDIUM / LOUD)
  - Preferred: capture from microphone using sounddevice
  - Optional: analyze an audio file (wav/flac) using soundfile
  - Fallback: simulated sample
- Light classification (LOW / MEDIUM / HIGH)
  - Preferred: capture one frame from webcam using OpenCV
  - Optional: analyze an image file using OpenCV
  - Fallback: simulated brightness

Usage examples:
  python module1.py                 # simulated inputs
  python module1.py --mic --cam     # use microphone and webcam if available
  python module1.py --audio my.wav --image photo.jpg
  python module1.py --duration 2    # capture 2 seconds audio when using mic

Optional Python dependencies:
  pip install numpy soundfile sounddevice opencv-python
(If a dependency is missing, the script will fall back to simulation or file-based analysis.)
"""

import argparse
import math
import sys
import time
import random

# Optional imports
try:
    import numpy as np
except Exception:
    np = None

try:
    import soundfile as sf
except Exception:
    sf = None

try:
    import sounddevice as sd
except Exception:
    sd = None

try:
    import cv2
except Exception:
    cv2 = None


# -------------------------
# Audio utilities
# -------------------------
def rms_from_array(arr):
    """Compute RMS of a 1-D numpy or list-like array."""
    if arr is None or len(arr) == 0:
        return 0.0
    # If numpy array: use vectorized
    try:
        a = np.asarray(arr, dtype=float)
        return float(np.sqrt(np.mean(a * a)))
    except Exception:
        s = 0.0
        for x in arr:
            s += float(x) * float(x)
        return math.sqrt(s / len(arr))


def classify_noise_rms(rms_value):
    """Heuristic thresholds for RMS to label noise level."""
    # These thresholds are heuristic and may need adjustment for real hardware
    if rms_value < 0.02:
        return "LOW"
    elif rms_value < 0.08:
        return "MEDIUM"
    else:
        return "LOUD"


def record_from_mic(duration=1.5, samplerate=44100, channels=1):
    """Record audio from default microphone for `duration` seconds.
    Returns numpy array of samples (mono) and sample rate.
    Requires sounddevice and numpy.
    """
    if sd is None:
        raise RuntimeError("sounddevice not installed or microphone not available.")
    if np is None:
        raise RuntimeError("numpy is required for microphone capture.")
    print(f"[audio] Recording from microphone for {duration:.2f}s...")
    try:
        recording = sd.rec(int(duration * samplerate), samplerate=samplerate, channels=channels, dtype='float32')
        sd.wait()
    except Exception as e:
        raise RuntimeError(f"Microphone capture failed: {e}")
    # If multi-channel, average to mono
    if recording.ndim > 1:
        recording = recording.mean(axis=1)
    return recording.flatten(), samplerate


def analyze_audio_file(path, max_seconds=2.0):
    """Read audio file using soundfile. Loads up to `max_seconds` seconds."""
    if sf is None:
        raise RuntimeError("soundfile not installed; cannot read audio files.")
    print(f"[audio] Loading audio file: {path}")
    data, sr = sf.read(path, dtype='float32')
    # If multi-channel, average to mono
    if data.ndim > 1:
        data = data.mean(axis=1)
    # Use first max_seconds seconds
    num = min(len(data), int(max_seconds * sr))
    window = data[:num]
    return window, sr


def simulate_audio_samples():
    """Create simulated samples representing quiet/medium/loud conditions."""
    choice = random.choice(['quiet', 'medium', 'loud'])
    if choice == 'quiet':
        arr = [0.0] * 1000
    else:
        rms_target = {'medium': 0.05, 'loud': 0.2}[choice]
        length = 44100 // 3
        arr = [math.sin(2 * math.pi * 440 * (i / 44100.0)) * (rms_target * 2) for i in range(length)]
    print(f"[audio] Simulated audio ({choice})")
    return arr, 44100


# -------------------------
# Light utilities
# -------------------------
def classify_brightness(mean_brightness):
    """Classify brightness level from mean pixel intensity (0-255)."""
    if mean_brightness < 60:
        return "LOW"
    elif mean_brightness < 160:
        return "MEDIUM"
    else:
        return "HIGH"


def capture_frame_from_camera(timeout=5.0):
    """Capture a single frame from the default webcam using OpenCV."""
    if cv2 is None:
        raise RuntimeError("opencv-python not installed or webcam not available.")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Could not open webcam (index 0).")
    start = time.time()
    frame = None
    while time.time() - start < timeout:
        ret, frame = cap.read()
        if ret and frame is not None:
            break
        time.sleep(0.1)
    cap.release()
    if frame is None:
        raise RuntimeError("Failed to capture frame from webcam.")
    return frame


def analyze_image_file(path):
    """Load image using OpenCV and return a captured frame (BGR)."""
    if cv2 is None:
        raise RuntimeError("opencv-python not installed; cannot read images.")
    img = cv2.imread(path)
    if img is None:
        raise FileNotFoundError(f"Could not read image at: {path}")
    return img


def compute_mean_brightness_from_bgr(frame):
    """Convert BGR frame to grayscale and compute mean brightness (0-255)."""
    if cv2 is None or np is None:
        # If numpy/opencv missing, estimate heuristically from Python lists
        flat = []
        try:
            for row in frame:
                for px in row:
                    # px likely a tuple/list (B,G,R)
                    flat.append(sum(px) / 3.0)
            mean_val = sum(flat) / len(flat)
            return float(mean_val)
        except Exception:
            # fallback random
            return float(random.uniform(0, 255))
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(np.mean(gray))


def simulate_brightness_value():
    v = random.uniform(0, 255)
    print(f"[light] Simulated brightness: {v:.1f}")
    return v


# -------------------------
# Main orchestration
# -------------------------
def run_detection(args):
    # ----- AUDIO PATH -----
    audio_rms = None
    audio_source = "none"
    try:
        if args.audio:
            samples, sr = analyze_audio_file(args.audio)
            audio_rms = rms_from_array(samples)
            audio_source = f"file:{args.audio}"
        elif args.mic:
            samples, sr = record_from_mic(duration=args.duration)
            audio_rms = rms_from_array(samples)
            audio_source = "microphone"
        else:
            samples, sr = simulate_audio_samples()
            audio_rms = rms_from_array(samples)
            audio_source = "simulated"
    except Exception as e:
        print(f"[audio] Warning: {e}")
        print("[audio] Falling back to simulation.")
        samples, sr = simulate_audio_samples()
        audio_rms = rms_from_array(samples)
        audio_source = "simulated"

    noise_label = classify_noise_rms(audio_rms)

    # ----- LIGHT PATH -----
    mean_brightness = None
    light_source = "none"
    try:
        if args.image:
            frame = analyze_image_file(args.image)
            mean_brightness = compute_mean_brightness_from_bgr(frame)
            light_source = f"image:{args.image}"
        elif args.cam:
            frame = capture_frame_from_camera()
            mean_brightness = compute_mean_brightness_from_bgr(frame)
            light_source = "webcam"
        else:
            mean_brightness = simulate_brightness_value()
            light_source = "simulated"
    except Exception as e:
        print(f"[light] Warning: {e}")
        print("[light] Falling back to simulation.")
        mean_brightness = simulate_brightness_value()
        light_source = "simulated"

    light_label = classify_brightness(mean_brightness)

    # Summary
    summary = {
        "audio": {
            "source": audio_source,
            "rms": round(audio_rms, 6),
            "label": noise_label
        },
        "light": {
            "source": light_source,
            "mean_brightness": round(mean_brightness, 2),
            "label": light_label
        }
    }
    return summary


def parse_args(argv):
    p = argparse.ArgumentParser(description="Module 1 - Context Detector (Noise + Light)")
    p.add_argument("--mic", action="store_true", help="Capture audio from microphone (requires sounddevice).")
    p.add_argument("--cam", action="store_true", help="Capture image from webcam (requires opencv).")
    p.add_argument("--audio", type=str, help="Path to audio file to analyze (wav/flac).")
    p.add_argument("--image", type=str, help="Path to image file to analyze.")
    p.add_argument("--duration", type=float, default=1.5, help="Duration (s) to record from mic when --mic used.")
    return p.parse_args(argv)


def pretty_print_summary(s):
    print("\n=== Module 1: Context Detector Result ===")
    print(f"Audio source : {s['audio']['source']}")
    print(f"Noise RMS    : {s['audio']['rms']}")
    print(f"Noise label  : {s['audio']['label']}")
    print("---")
    print(f"Light source : {s['light']['source']}")
    print(f"Mean brightness : {s['light']['mean_brightness']}")
    print(f"Light label  : {s['light']['label']}")
    print("========================================\n")


def main(argv=None):
    if argv is None:
        argv = sys.argv[1:]
    args = parse_args(argv)
    summary = run_detection(args)
    pretty_print_summary(summary)
    # Also print a machine-readable line (JSON-like)
    try:
        import json
        print("JSON summary:")
        print(json.dumps(summary, indent=2))
    except Exception:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
