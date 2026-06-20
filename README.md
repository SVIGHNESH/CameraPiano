# AI Virtual Piano

Play a piano in the air with your hands. Uses your webcam + MediaPipe hand
tracking, with a real-time polyphonic synth (numpy + sounddevice).

## Features
- Polyphonic — play chords with multiple fingers / both hands
- Full octave with black keys (sharps)
- 4 instruments: Piano, Organ, Synth, Bell (ADSR envelopes)
- Octave shift & volume control
- Record / playback / loop your performance
- Hand skeleton overlay, key highlighting, particle effects, HUD

## Requirements
- Python 3.9+
- A webcam
- **PortAudio** system library (needed by `sounddevice`):
  - Arch: `sudo pacman -S portaudio`
  - Debian/Ubuntu: `sudo apt install libportaudio2`
  - macOS: `brew install portaudio`
  - Windows: bundled with the wheel — nothing to install

## Setup
```bash
python -m venv venv
source venv/bin/activate          # Windows: venv\Scripts\activate
pip install -r requirements.txt
python second.py
```

The MediaPipe hand model (`hand_landmarker.task`) downloads automatically on
first run.

## Camera selection
The app auto-detects the first working camera. If it picks the wrong one
(e.g. a virtual webcam), force a specific index:

```bash
CAMERA_INDEX=1 python second.py    # Windows: set CAMERA_INDEX=1
```

## Controls
| Key   | Action                          |
|-------|---------------------------------|
| `1-4` | Instrument (Piano/Organ/Synth/Bell) |
| `[` `]` | Octave down / up              |
| `-` `=` | Volume down / up              |
| `r`   | Record on/off                   |
| `p`   | Play / stop recording           |
| `l`   | Toggle loop playback            |
| `c`   | Clear recording                 |
| `q`   | Quit                            |
