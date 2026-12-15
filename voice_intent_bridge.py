"""Offline Whisper + local Ollama (1.4B) -> USB Serial (ESP32 ESP-NOW) intent bridge.

Architecture:
  Host Mic -> Offline Whisper (STT) -> Local Ollama (~1.4B) Intent Parser
           -> USB Serial -> ESP32 #1 (ESP-NOW TX) -> ESP32 #2 (Motors + Ultrasonic)

Includes `--sim` mode (no Whisper, Ollama, or ESP32 hardware required).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from typing import Iterable, Optional, Protocol, Sequence


VALID_COMMANDS = ("FORWARD", "BACKWARD", "LEFT", "RIGHT", "STOP")
MOTION_COMMANDS = {"FORWARD", "BACKWARD", "LEFT", "RIGHT"}
DEFAULT_OLLAMA_URL = os.getenv("OLLAMA_URL", "http://localhost:11434/api/generate")
DEFAULT_OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")  # Set to your local 1.4B/1.5B Ollama tag


class SerialLike(Protocol):
    def write(self, data: bytes) -> int: ...


def fast_stop_detected(transcript: str) -> bool:
    """Fast-path check for urgent stop words before invoking the LLM."""
    tokens = set(re.findall(r"[a-z]+", transcript.lower()))
    return bool(tokens & {"stop", "halt", "freeze"})


def parse_intent_response(raw_text: str) -> Optional[str]:
    """Extract a single unambiguous command from LLM text or JSON output."""
    text = raw_text.strip()
    if not text:
        return None

    # Handle JSON output like {"command": "FORWARD"} if returned by the model.
    if text.startswith("{"):
        try:
            payload = json.loads(text)
            if isinstance(payload, dict) and "command" in payload:
                cmd = str(payload["command"]).strip().upper()
                if cmd in VALID_COMMANDS:
                    return cmd
        except (ValueError, TypeError):
            pass

    tokens = re.findall(r"[A-Z_]+", text.upper())
    if "STOP" in tokens:
        return "STOP"

    found = {tok for tok in tokens if tok in MOTION_COMMANDS}
    if len(found) == 1:
        return next(iter(found))
    return None


def fallback_keyword_intent(transcript: str) -> Optional[str]:
    """Deterministic safety fallback when Ollama is offline or timed out."""
    if fast_stop_detected(transcript):
        return "STOP"

    tokens = set(re.findall(r"[a-z]+", transcript.lower()))
    matches = set()
    if tokens & {"forward", "ahead", "straight"}:
        matches.add("FORWARD")
    if tokens & {"backward", "back", "reverse"}:
        matches.add("BACKWARD")
    if "left" in tokens:
        matches.add("LEFT")
    if "right" in tokens:
        matches.add("RIGHT")

    if len(matches) == 1:
        return next(iter(matches))
    return None


class OllamaIntentParser:
    """Parses spoken transcripts into robot motion commands via a local Ollama server."""

    def __init__(
        self,
        model: str = DEFAULT_OLLAMA_MODEL,
        url: str = DEFAULT_OLLAMA_URL,
        timeout_s: float = 2.5,
        opener=urllib.request.urlopen,
    ):
        self.model = model
        self.url = url
        self.timeout_s = timeout_s
        self._opener = opener

    def build_prompt(self, transcript: str) -> str:
        return (
            "Convert the robot voice command into exactly ONE token from: "
            "FORWARD, BACKWARD, LEFT, RIGHT, STOP, UNKNOWN.\n"
            "Output ONLY the single uppercase token.\n"
            f"Voice transcript: {transcript.strip()}\n"
            "Token:"
        )

    def parse(self, transcript: str) -> Optional[str]:
        if not transcript or not transcript.strip():
            return None

        # Safety fast-path: never wait on LLM inference for an explicit stop.
        if fast_stop_detected(transcript):
            return "STOP"

        body = json.dumps(
            {
                "model": self.model,
                "prompt": self.build_prompt(transcript),
                "stream": False,
                "options": {"temperature": 0.0, "num_predict": 8},
            }
        ).encode("utf-8")

        req = urllib.request.Request(
            self.url,
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with self._opener(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            cmd = parse_intent_response(str(data.get("response", "")))
            return cmd if cmd is not None else fallback_keyword_intent(transcript)
        except (urllib.error.URLError, TimeoutError, ValueError, OSError):
            return fallback_keyword_intent(transcript)


class CommandBridge:
    """Maintains active motion state, serial transmission, and auto-stop watchdog."""

    def __init__(
        self,
        serial_conn: SerialLike,
        heartbeat_s: float = 0.2,
        max_move_s: float = 3.0,
    ):
        self.serial = serial_conn
        self.heartbeat_s = heartbeat_s
        self.max_move_s = max_move_s
        self.active_cmd = "STOP"
        self.active_since = 0.0
        self.last_tx = -heartbeat_s

    def handle_command(self, cmd: Optional[str], now: float) -> str:
        if cmd not in VALID_COMMANDS:
            return self.active_cmd
        self.active_cmd = cmd
        self.active_since = now
        self._send(self.active_cmd, now)
        return self.active_cmd

    def tick(self, now: float) -> str:
        if self.active_cmd != "STOP" and (now - self.active_since) > self.max_move_s:
            self.active_cmd = "STOP"
            self._send("STOP", now)
        elif (now - self.last_tx) >= self.heartbeat_s:
            self._send(self.active_cmd, now)
        return self.active_cmd

    def _send(self, cmd: str, now: float) -> None:
        self.serial.write(f"{cmd}\n".encode("ascii"))
        self.last_tx = now


class _PrintSerial:
    def __init__(self) -> None:
        self.sent: list[str] = []

    def write(self, data: bytes) -> int:
        msg = data.decode("ascii", errors="replace").strip()
        self.sent.append(msg)
        return len(data)


def run_sim(transcripts: Optional[Sequence[str]] = None) -> list[str]:
    """Hardware-free demo running sample voice transcripts through parser + safety bridge."""
    samples = transcripts or (
        "please move ahead slowly",
        "turn left now",
        "go left or right maybe",   # ambiguous -> ignored (stays LEFT until timeout/stop)
        "wait stop immediately",    # fast-path STOP override
        "reverse a little bit",
    )
    serial_mock = _PrintSerial()
    # In --sim mode, simulate local parser fallback without requiring a live Ollama server.
    parser = OllamaIntentParser(opener=lambda *args, **kwargs: (_ for _ in ()).throw(OSError("sim mode")))
    bridge = CommandBridge(serial_mock)

    t = 0.0
    for phrase in samples:
        cmd = parser.parse(phrase)
        active = bridge.handle_command(cmd, now=t)
        print(f"t={t:4.1f}s transcript={phrase!r:32s} parsed={str(cmd):8s} active={active}")
        t += 0.5

    # Advance clock past max_move_s to demonstrate auto-stop watchdog.
    t += 3.5
    active = bridge.tick(now=t)
    print(f"t={t:4.1f}s (watchdog check) -> active={active}")
    return serial_mock.sent


def run_hardware(port: str, baud: int, model: str, whisper_model: str) -> None:
    """Live microphone Whisper + Ollama -> USB Serial loop (requires optional packages)."""
    import numpy as np
    import serial
    import sounddevice as sd
    from faster_whisper import WhisperModel

    stt = WhisperModel(whisper_model, device="cpu", compute_type="int8")
    parser = OllamaIntentParser(model=model)

    with serial.Serial(port, baud, timeout=0.1) as ser:
        bridge = CommandBridge(ser)
        print(f"Listening (Whisper={whisper_model}, Ollama={model}, Serial={port}@{baud})...")
        sample_rate = 16000
        chunk_s = 2.0
        try:
            while True:
                audio = sd.rec(int(chunk_s * sample_rate), samplerate=sample_rate, channels=1, dtype="float32")
                sd.wait()
                segments, _ = stt.transcribe(np.squeeze(audio), language="en")
                transcript = " ".join(seg.text for seg in segments).strip()
                now = time.monotonic()
                if transcript:
                    cmd = parser.parse(transcript)
                    active = bridge.handle_command(cmd, now=now)
                    print(f"Heard: {transcript!r} -> {cmd} (active={active})")
                else:
                    bridge.tick(now=now)
        except KeyboardInterrupt:
            bridge.handle_command("STOP", now=time.monotonic())
            print("Stopped.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Offline Whisper + Ollama Robot Voice Bridge")
    ap.add_argument("--sim", action="store_true", help="run hardware-free simulation")
    ap.add_argument("--port", default="/dev/ttyUSB0", help="ESP32 #1 USB serial port")
    ap.add_argument("--baud", type=int, default=115200, help="Serial baud rate")
    ap.add_argument("--ollama-model", default=DEFAULT_OLLAMA_MODEL, help="Local Ollama model tag")
    ap.add_argument("--whisper-model", default="base.en", help="Offline Whisper model size")
    args = ap.parse_args()

    if args.sim:
        run_sim()
    else:
        run_hardware(args.port, args.baud, args.ollama_model, args.whisper_model)


if __name__ == "__main__":
    main()
