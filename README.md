# Offline Voice-Controlled Robot Prototype (Whisper + Local 1.4B Ollama)

Host-side Python voice-to-intent pipeline and safety bridge designed for an offline voice-controlled mobile robot (**Whisper** speech-to-text → local **~1.4B Ollama** LLM intent parser → USB Serial → **ESP32 #1 → ESP-NOW → ESP32 #2** with motor driver + ultrasonic obstacle stop).

> **Status:** Verified in hardware-free simulation (`--sim`) and `5/5` unit tests (`test_voice_intent_bridge.py` with mocked Ollama & serial transport). Live microphone/Ollama execution (`--port`) and the dual-ESP32 motor/ultrasonic sketches require your local model tag and physical hardware pinout.

---

## System Architecture

```text
Host Mic ─▶ Offline Whisper (STT) ─▶ Local Ollama ~1.4B (Intent -> F/B/L/R/STOP)
                                                │
                                          USB Serial
                                                ▼
                          ESP32 #1 ──[ESP-NOW]──▶ ESP32 #2 (+ Ultrasonic Stop) ─▶ Motors
```

### Key Safety & Engineering Design
- **Fast-Path E-Stop:** Any utterance containing `stop`, `halt`, or `freeze` immediately commands `STOP` without waiting on LLM inference latency.
- **No Ambiguous Guesses:** Conflicting or unparseable model outputs (`"Either LEFT or RIGHT"`, `"UNKNOWN"`) return `None` rather than guessing a movement direction.
- **Deterministic Fallback:** If the local Ollama server times out or is unreachable, a strict single-intent keyword fallback keeps stop/safe commands operational.
- **Motion Watchdog (`CommandBridge`):** Resends active heartbeats (`0.2 s`) and auto-resets motion to `STOP` after `3.0 s` unless refreshed.

---

## Repository Structure

```text
offline-voice-robot-prototype/
├── voice_intent_bridge.py        # Whisper + Ollama intent parser, safety bridge & --sim mode
├── test_voice_intent_bridge.py   # Unit tests (LLM parsing, fast-stop, fallback, watchdog, sim)
├── requirements.txt              # Optional runtime deps for live mic/Whisper/Serial
├── .gitignore
└── README.md
```

---

## Quick Start (No Hardware Needed)

Run unit tests (Python standard library only):
```bash
python -m unittest -v test_voice_intent_bridge.py
```

Run built-in simulation:
```bash
python voice_intent_bridge.py --sim
```

### Live Host Mode (With Local Ollama + Whisper + ESP32 #1)
```bash
pip install -r requirements.txt
# Ensure Ollama is running locally with your 1.4B/1.5B model:
python voice_intent_bridge.py --port /dev/ttyUSB0 --ollama-model <your-1.4b-model-tag> --whisper-model base.en
```
