import io
import json
import unittest
import urllib.error

import voice_intent_bridge as vb


class _FakeHttpResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close()
        return False


class _RecordingSerial:
    def __init__(self) -> None:
        self.lines: list[str] = []

    def write(self, data: bytes) -> int:
        self.lines.append(data.decode("ascii"))
        return len(data)


class VoiceIntentBridgeTests(unittest.TestCase):
    def test_parse_intent_response_handles_clean_json_and_ambiguous(self):
        self.assertEqual(vb.parse_intent_response("FORWARD"), "FORWARD")
        self.assertEqual(vb.parse_intent_response('{"command": "left"}'), "LEFT")
        self.assertEqual(vb.parse_intent_response("Move BACKWARD now"), "BACKWARD")
        self.assertEqual(vb.parse_intent_response("FORWARD then STOP!"), "STOP")
        self.assertIsNone(vb.parse_intent_response("Either LEFT or RIGHT"))
        self.assertIsNone(vb.parse_intent_response("UNKNOWN"))

    def test_ollama_parser_uses_mocked_response_and_fast_stop(self):
        called = {"count": 0}

        def fake_urlopen(req, timeout=2.5):
            called["count"] += 1
            payload = {"response": "RIGHT"}
            return _FakeHttpResponse(json.dumps(payload).encode("utf-8"))

        parser = vb.OllamaIntentParser(model="test-1.4b", opener=fake_urlopen)

        # Fast-path STOP bypasses LLM call completely
        self.assertEqual(parser.parse("please stop right now"), "STOP")
        self.assertEqual(called["count"], 0)

        # Normal phrase invokes mocked Ollama endpoint
        self.assertEqual(parser.parse("turn slightly clockwise"), "RIGHT")
        self.assertEqual(called["count"], 1)

    def test_ollama_offline_falls_back_safely(self):
        def failing_urlopen(req, timeout=2.5):
            raise urllib.error.URLError("connection refused")

        parser = vb.OllamaIntentParser(opener=failing_urlopen)
        self.assertEqual(parser.parse("move ahead"), "FORWARD")
        self.assertEqual(parser.parse("go back"), "BACKWARD")
        self.assertIsNone(parser.parse("go left and right"))

    def test_command_bridge_serial_and_watchdog_autostop(self):
        ser = _RecordingSerial()
        bridge = vb.CommandBridge(ser, heartbeat_s=0.2, max_move_s=3.0)

        self.assertEqual(bridge.handle_command("FORWARD", now=0.0), "FORWARD")
        self.assertEqual(bridge.handle_command(None, now=0.5), "FORWARD")  # ignores None
        self.assertEqual(bridge.tick(now=0.5), "FORWARD")
        self.assertEqual(bridge.tick(now=3.5), "STOP")  # > max_move_s triggers STOP

        self.assertEqual(ser.lines[0], "FORWARD\n")
        self.assertEqual(ser.lines[-1], "STOP\n")

    def test_run_sim_completes(self):
        sent = vb.run_sim()
        self.assertEqual(sent, ["FORWARD", "LEFT", "STOP", "BACKWARD", "STOP"])


if __name__ == "__main__":
    unittest.main()
