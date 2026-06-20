import cv2
import mediapipe as mp
import numpy as np
import time
import os
import math
import threading
import urllib.request

import sounddevice as sd

# =====================================
# DOWNLOAD HAND MODEL
# =====================================

model_path = "hand_landmarker.task"

if not os.path.exists(model_path):
    print("Downloading MediaPipe Hand Model...")
    url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
    urllib.request.urlretrieve(url, model_path)

# =====================================
# AUDIO ENGINE  (polyphonic real-time synth)
# =====================================

SR = 44100          # sample rate
BLOCK = 256         # callback block size (low latency)

# Note names within one octave and their frequency in octave 4
SEMITONES = {
    "C": 261.63, "C#": 277.18, "D": 293.66, "D#": 311.13,
    "E": 329.63, "F": 349.23, "F#": 369.99, "G": 392.00,
    "G#": 415.30, "A": 440.00, "A#": 466.16, "B": 493.88,
}

# Instruments = additive-synthesis harmonic recipes + ADSR (seconds)
INSTRUMENTS = [
    {"name": "Piano",  "harmonics": [1.0, 0.6, 0.4, 0.25, 0.12, 0.06],
     "attack": 0.005, "decay": 1.6, "sustain": 0.0,  "release": 0.25},
    {"name": "Organ",  "harmonics": [1.0, 0.5, 0.33, 0.25, 0.2],
     "attack": 0.02,  "decay": 0.1, "sustain": 0.85, "release": 0.15},
    {"name": "Synth",  "harmonics": [1.0, 0.0, 0.5, 0.0, 0.3, 0.0, 0.2],
     "attack": 0.01,  "decay": 0.2, "sustain": 0.6,  "release": 0.3},
    {"name": "Bell",   "harmonics": [1.0, 0.0, 0.0, 0.9, 0.0, 0.5, 0.0, 0.3],
     "attack": 0.002, "decay": 2.2, "sustain": 0.0,  "release": 0.4},
]


class Voice:
    """One sounding note with its own phase + ADSR envelope."""

    def __init__(self, freq, instrument, velocity):
        self.freq = freq
        self.harmonics = instrument["harmonics"]
        self.norm = sum(instrument["harmonics"])
        self.attack = max(instrument["attack"] * SR, 1)
        self.decay = max(instrument["decay"] * SR, 1)
        self.sustain = instrument["sustain"]
        self.release = max(instrument["release"] * SR, 1)
        self.velocity = velocity
        self.phase = 0.0
        self.env = 0.0
        self.state = "attack"
        self.dead = False

    def note_off(self):
        if self.state != "release":
            self.state = "release"

    def _envelope(self, n):
        env = np.empty(n)
        i, e, st = 0, self.env, self.state
        while i < n:
            if st == "attack":
                rate = 1.0 / self.attack
                need = int(math.ceil((1.0 - e) / rate))
                m = min(need, n - i)
                env[i:i + m] = e + rate * np.arange(1, m + 1)
                if m: e = env[i + m - 1]
                i += m
                if e >= 1.0 - 1e-6:
                    e, st = 1.0, "decay"
            elif st == "decay":
                rate = (1.0 - self.sustain) / self.decay
                need = int(math.ceil((e - self.sustain) / rate)) if rate > 0 else n
                m = min(need, n - i)
                env[i:i + m] = e - rate * np.arange(1, m + 1)
                if m: e = env[i + m - 1]
                i += m
                if e <= self.sustain + 1e-6:
                    e, st = self.sustain, "sustain"
                    if self.sustain <= 1e-6:
                        self.dead = True
                        env[i:n] = 0.0
                        break
            elif st == "sustain":
                env[i:n] = e
                i = n
            else:  # release
                rate = e / self.release
                need = int(math.ceil(e / rate)) if rate > 0 else n
                m = min(need, n - i)
                env[i:i + m] = np.clip(e - rate * np.arange(1, m + 1), 0, None)
                if m: e = env[i + m - 1]
                i += m
                if e <= 1e-5:
                    e, self.dead = 0.0, True
                    env[i:n] = 0.0
                    break
        self.env, self.state = e, st
        return env

    def render(self, n):
        env = self._envelope(n)
        idx = np.arange(n)
        base = self.phase + 2 * np.pi * self.freq * idx / SR
        sig = np.zeros(n)
        for k, amp in enumerate(self.harmonics):
            if amp:
                sig += amp * np.sin((k + 1) * base)
        self.phase = (self.phase + 2 * np.pi * self.freq * n / SR) % (2 * np.pi)
        return (sig / self.norm) * env * self.velocity


class Synth:
    def __init__(self):
        self.voices = {}
        self.lock = threading.Lock()
        self.master = 0.35
        self.instrument = 0
        self.stream = sd.OutputStream(
            samplerate=SR, channels=1, blocksize=BLOCK,
            dtype="float32", callback=self._callback)

    def _callback(self, outdata, frames, t, status):
        mix = np.zeros(frames)
        with self.lock:
            for key, v in list(self.voices.items()):
                mix += v.render(frames)
                if v.dead:
                    del self.voices[key]
        np.clip(mix * self.master, -1.0, 1.0, out=mix)
        outdata[:, 0] = mix

    def note_on(self, key, freq, velocity=0.9):
        with self.lock:
            self.voices[key] = Voice(freq, INSTRUMENTS[self.instrument], velocity)

    def note_off(self, key):
        with self.lock:
            if key in self.voices:
                self.voices[key].note_off()

    def start(self):
        self.stream.start()

    def stop(self):
        self.stream.stop()
        self.stream.close()


synth = Synth()
synth.start()

# =====================================
# MEDIAPIPE SETUP
# =====================================

BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode

options = HandLandmarkerOptions(
    base_options=BaseOptions(model_asset_path=model_path),
    num_hands=2,
    running_mode=VisionRunningMode.IMAGE,
    min_hand_detection_confidence=0.6,
    min_hand_presence_confidence=0.6,
    min_tracking_confidence=0.6,
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]
TRIGGER_TIPS = [8, 12, 16, 20]   # index, middle, ring, pinky tips

# =====================================
# CAMERA
# =====================================

def open_camera(max_index=5):
    """Find the first camera index that actually yields a frame.

    Override with the CAMERA_INDEX env var if auto-detect picks the wrong one.
    """
    forced = os.environ.get("CAMERA_INDEX")
    candidates = [int(forced)] if forced is not None else range(max_index)
    for idx in candidates:
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, _ = cap.read()
            if ok:
                print(f"Using camera index {idx}")
                return cap
        cap.release()
    raise RuntimeError(
        "No working camera found. Plug one in, or set CAMERA_INDEX=<n>.")


cap = open_camera()
cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

W, H = 1280, 720

# =====================================
# PIANO LAYOUT  (white + black keys, one octave)
# =====================================

WHITE_NOTES = ["C", "D", "E", "F", "G", "A", "B"]
WHITE_W = W // 7          # ~182
KEY_TOP = 470
WHITE_H = 240
BLACK_W = 104
BLACK_H = 150
# black keys sit after white indices 0,1,3,4,5
BLACK_AFTER = {0: "C#", 1: "D#", 3: "F#", 4: "G#", 5: "A#"}


def build_keys():
    white, black = [], []
    for i, note in enumerate(WHITE_NOTES):
        x = i * WHITE_W
        white.append({"x": x, "y": KEY_TOP, "w": WHITE_W, "h": WHITE_H, "note": note})
    for i, note in BLACK_AFTER.items():
        cx = (i + 1) * WHITE_W
        black.append({"x": cx - BLACK_W // 2, "y": KEY_TOP, "w": BLACK_W, "h": BLACK_H, "note": note})
    return white, black


WHITE_KEYS, BLACK_KEYS = build_keys()


def note_freq(note, octave):
    return SEMITONES[note] * (2 ** octave)


# =====================================
# STATE
# =====================================

octave = 0                       # octave offset (-2..+2)
sustaining = set()               # note labels currently held down by fingers
particles = []                   # visual note bursts
recording = False
playing = False
record_events = []               # (t_rel, "on"/"off", note)
record_start = 0.0
play_start = 0.0
play_idx = 0
loop_play = True
fps_t = time.time()
fps = 0.0

print("=" * 46)
print(" AI VIRTUAL PIANO  ")
print("=" * 46)
print(" Play     : move fingertips over the keys")
print(" 1-4      : Piano / Organ / Synth / Bell")
print(" [ / ]    : octave down / up")
print(" - / =    : volume down / up")
print(" r        : record on/off     p : play/stop")
print(" c        : clear recording   l : loop on/off")
print(" q        : quit")
print("=" * 46)


def spawn_particles(cx, cy, color):
    for _ in range(8):
        ang = np.random.uniform(0, 2 * np.pi)
        spd = np.random.uniform(1.5, 4.0)
        particles.append({
            "x": float(cx), "y": float(cy),
            "vx": math.cos(ang) * spd,
            "vy": -abs(math.sin(ang) * spd) - 2.0,
            "life": 1.0, "color": color,
        })


def hud(frame, text, pos, scale=0.7, color=(255, 255, 255), thick=2):
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale,
                (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(frame, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale,
                color, thick, cv2.LINE_AA)


# =====================================
# MAIN LOOP
# =====================================

with HandLandmarker.create_from_options(options) as landmarker:

    while True:
        success, frame = cap.read()
        if not success:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = landmarker.detect(mp_image)

        now = time.time()
        active_notes = set()       # notes currently touched this frame
        fingertips = []            # (x, y) for visuals

        # ---- collect touched keys from all hands / fingers ----
        if results.hand_landmarks:
            for hand in results.hand_landmarks:
                pts = [(int(lm.x * W), int(lm.y * H)) for lm in hand]

                # skeleton
                for a, b in HAND_CONNECTIONS:
                    cv2.line(frame, pts[a], pts[b], (0, 180, 255), 2, cv2.LINE_AA)
                for (px, py) in pts:
                    cv2.circle(frame, (px, py), 3, (0, 255, 0), -1)

                for tip in TRIGGER_TIPS:
                    px, py = pts[tip]
                    fingertips.append((px, py))
                    hit = None
                    for k in BLACK_KEYS:            # black keys are on top
                        if k["x"] < px < k["x"] + k["w"] and k["y"] < py < k["y"] + k["h"]:
                            hit = k["note"]
                            break
                    if hit is None:
                        for k in WHITE_KEYS:
                            if k["x"] < px < k["x"] + k["w"] and k["y"] < py < k["y"] + k["h"]:
                                hit = k["note"]
                                break
                    if hit:
                        active_notes.add(hit)

        # ---- note on/off transitions ----
        new_on = active_notes - sustaining
        new_off = sustaining - active_notes
        for note in new_on:
            f = note_freq(note, octave)
            synth.note_on(note, f)
            # particle burst at key center
            kc = next((k for k in WHITE_KEYS + BLACK_KEYS if k["note"] == note), None)
            if kc:
                spawn_particles(kc["x"] + kc["w"] // 2, kc["y"], (255, 0, 255))
            if recording:
                record_events.append((now - record_start, "on", note))
        for note in new_off:
            synth.note_off(note)
            if recording:
                record_events.append((now - record_start, "off", note))
        sustaining = active_notes

        # ---- playback ----
        if playing and record_events:
            elapsed = now - play_start
            while play_idx < len(record_events) and record_events[play_idx][0] <= elapsed:
                _, kind, note = record_events[play_idx]
                if kind == "on":
                    synth.note_on(note, note_freq(note, octave), 0.8)
                    kc = next((k for k in WHITE_KEYS + BLACK_KEYS if k["note"] == note), None)
                    if kc:
                        spawn_particles(kc["x"] + kc["w"] // 2, kc["y"], (0, 200, 255))
                else:
                    synth.note_off(note)
                play_idx += 1
            if play_idx >= len(record_events):
                if loop_play:
                    play_idx = 0
                    play_start = now
                else:
                    playing = False

        # ---- draw white keys ----
        for k in WHITE_KEYS:
            on = k["note"] in active_notes
            col = (120, 255, 120) if on else (245, 245, 245)
            cv2.rectangle(frame, (k["x"], k["y"]), (k["x"] + k["w"], k["y"] + k["h"]), col, -1)
            cv2.rectangle(frame, (k["x"], k["y"]), (k["x"] + k["w"], k["y"] + k["h"]), (40, 40, 40), 2)
            cv2.putText(frame, k["note"], (k["x"] + k["w"] // 2 - 18, k["y"] + k["h"] - 25),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.1, (60, 60, 60), 3, cv2.LINE_AA)

        # ---- draw black keys (on top) ----
        for k in BLACK_KEYS:
            on = k["note"] in active_notes
            col = (60, 200, 60) if on else (25, 25, 25)
            cv2.rectangle(frame, (k["x"], k["y"]), (k["x"] + k["w"], k["y"] + k["h"]), col, -1)
            cv2.rectangle(frame, (k["x"], k["y"]), (k["x"] + k["w"], k["y"] + k["h"]), (0, 0, 0), 2)
            cv2.putText(frame, k["note"], (k["x"] + 12, k["y"] + k["h"] - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (230, 230, 230), 2, cv2.LINE_AA)

        # ---- fingertip glow ----
        for (px, py) in fingertips:
            cv2.circle(frame, (px, py), 16, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.circle(frame, (px, py), 5, (0, 255, 255), -1, cv2.LINE_AA)

        # ---- particles ----
        alive = []
        for p in particles:
            p["x"] += p["vx"]
            p["y"] += p["vy"]
            p["vy"] += 0.15
            p["life"] -= 0.03
            if p["life"] > 0:
                r = int(6 * p["life"]) + 1
                c = tuple(int(ch * p["life"]) for ch in p["color"])
                cv2.circle(frame, (int(p["x"]), int(p["y"])), r, c, -1, cv2.LINE_AA)
                alive.append(p)
        particles = alive

        # ---- HUD ----
        fps = 0.9 * fps + 0.1 * (1.0 / max(now - fps_t, 1e-3))
        fps_t = now

        cv2.rectangle(frame, (0, 0), (W, 70), (20, 20, 20), -1)
        hud(frame, "AI Virtual Piano", (20, 45), 1.0, (0, 255, 255), 3)
        hud(frame, f"Instrument: {INSTRUMENTS[synth.instrument]['name']}", (430, 30), 0.7)
        hud(frame, f"Octave: {octave:+d}", (430, 58), 0.7)
        hud(frame, f"Vol: {int(synth.master * 100)}%", (640, 30), 0.7)
        hud(frame, f"FPS: {int(fps)}", (640, 58), 0.7)
        hud(frame, f"Notes: {' '.join(sorted(active_notes)) or '-'}", (800, 30), 0.7, (0, 255, 120))

        if recording:
            hud(frame, "REC", (W - 130, 30), 0.9, (0, 0, 255), 3)
            cv2.circle(frame, (W - 150, 22), 10, (0, 0, 255), -1)
        if playing:
            hud(frame, "PLAY", (W - 130, 58), 0.8, (0, 255, 0), 2)
        if record_events:
            hud(frame, f"{len(record_events)} ev", (800, 58), 0.6, (200, 200, 200))

        cv2.imshow("AI Virtual Piano", frame)

        # ---- keyboard ----
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key in (ord("1"), ord("2"), ord("3"), ord("4")):
            synth.instrument = key - ord("1")
        elif key == ord("["):
            octave = max(-3, octave - 1)
        elif key == ord("]"):
            octave = min(3, octave + 1)
        elif key == ord("-"):
            synth.master = max(0.0, synth.master - 0.05)
        elif key in (ord("="), ord("+")):
            synth.master = min(1.0, synth.master + 0.05)
        elif key == ord("r"):
            recording = not recording
            if recording:
                record_events = []
                record_start = time.time()
            else:
                # release any held notes in the recording
                for n in list(sustaining):
                    record_events.append((time.time() - record_start, "off", n))
        elif key == ord("p"):
            if record_events:
                playing = not playing
                play_idx = 0
                play_start = time.time()
        elif key == ord("l"):
            loop_play = not loop_play
        elif key == ord("c"):
            record_events = []
            playing = False

cap.release()
cv2.destroyAllWindows()
synth.stop()
