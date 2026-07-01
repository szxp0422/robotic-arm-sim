"""
llm_target_selector.py
Uses a local LLM to match natural-language user commands to detected objects.

Strategy: instead of running a full VLM (heavy), we feed the LLM:
  - The list of detected objects (from YOLO) with their depths
  - The user's natural language command

The LLM picks which object class to target and returns structured JSON.

Uses Ollama running locally on the Jetson with Llama 3.1 8B.

Setup once:
    curl -fsSL https://ollama.com/install.sh | sh
    ollama pull llama3.1:8b
    sudo systemctl start ollama

Usage:
    from llm_target_selector import LLMTargetSelector

    sel = LLMTargetSelector()
    detection = sel.select(
        user_command="pick up the bottle",
        detections=[
            {"class": "bottle",  "x": 0.12, "y": -0.05, "z": 0.45, "conf": 0.91},
            {"class": "cup",     "x": -0.08,"y": 0.03,  "z": 0.38, "conf": 0.85},
            {"class": "person",  "x": 0.0,  "y": 0.2,   "z": 1.5,  "conf": 0.97},
        ]
    )
    # Returns: {"class": "bottle", "x": 0.12, "y": -0.05, "z": 0.45, ...}
    # or None if no match
"""

import json
import re
from typing import Optional

try:
    import requests
except ImportError:
    raise ImportError(
        "requests not installed. Run: pip install requests --break-system-packages")


OLLAMA_URL   = "http://localhost:11434/api/generate"
DEFAULT_MODEL = "llama3.1:8b"   # or "llama3.2:3b" for faster but less accurate

# System prompt — tells the LLM how to behave
SYSTEM_PROMPT = """You are a robotic arm controller assistant. Given a user's \
natural language command and a list of detected objects in the scene, you must \
identify which single object the user wants to interact with.

Rules:
- Reply with ONLY a JSON object. No explanation, no markdown fences.
- The JSON must have keys: "class" (string, exact match from detected objects), \
"reason" (one short sentence), and "action" (one of: "pick", "move", "point", "none").
- If no detected object matches the command, set class to null.
- If the user asks about a person, never select "person" for a pick action — \
respond with action "none" and explain it's unsafe.
- Match user phrases generously: "the drink" → "bottle" or "cup", \
"the red thing" → look at colors implied by class names."""


class LLMTargetSelector:
    def __init__(self, model: str = DEFAULT_MODEL,
                 url: str = OLLAMA_URL,
                 timeout: float = 30.0):
        self.model   = model
        self.url     = url
        self.timeout = timeout
        # Verify Ollama is running and the model is available
        self._verify()

    def _verify(self) -> None:
        try:
            r = requests.get("http://localhost:11434/api/tags", timeout=5)
            r.raise_for_status()
            models = [m["name"] for m in r.json().get("models", [])]
            if not any(self.model in m for m in models):
                raise RuntimeError(
                    f"Model '{self.model}' not found in Ollama. "
                    f"Available: {models}. "
                    f"Pull it with: ollama pull {self.model}")
        except requests.exceptions.ConnectionError:
            raise RuntimeError(
                "Cannot reach Ollama at localhost:11434. "
                "Start it with: sudo systemctl start ollama")

    def _format_prompt(self, user_command: str, detections: list) -> str:
        det_lines = []
        for i, d in enumerate(detections):
            line = (f"{i+1}. class={d['class']}, "
                    f"position=({d['x']:+.2f}, {d['y']:+.2f}, {d['z']:.2f})m, "
                    f"confidence={d['conf']:.2f}")
            det_lines.append(line)
        det_text = "\n".join(det_lines) if det_lines else "(none)"

        return (f"Detected objects in scene:\n{det_text}\n\n"
                f"User command: \"{user_command}\"\n\n"
                "Respond with JSON only.")

    def select(self, user_command: str,
               detections: list) -> Optional[dict]:
        """
        Pick a target object from detections based on user_command.
        Returns the matching detection dict (with action/reason added),
        or None if no good match.
        """
        if not detections:
            return None

        prompt = self._format_prompt(user_command, detections)

        try:
            r = requests.post(
                self.url,
                json={
                    "model":   self.model,
                    "system":  SYSTEM_PROMPT,
                    "prompt":  prompt,
                    "stream":  False,
                    "format":  "json",  # forces JSON output
                    "options": {"temperature": 0.1},
                },
                timeout=self.timeout)
            r.raise_for_status()
            response_text = r.json()["response"].strip()
        except Exception as e:
            print(f"[LLM] error: {e}")
            return None

        # Parse JSON response
        try:
            llm_result = json.loads(response_text)
        except json.JSONDecodeError:
            # Sometimes the model wraps JSON in markdown — try extracting
            match = re.search(r'\{.*\}', response_text, re.DOTALL)
            if not match:
                print(f"[LLM] couldn't parse JSON from: {response_text}")
                return None
            try:
                llm_result = json.loads(match.group(0))
            except json.JSONDecodeError:
                print(f"[LLM] invalid JSON: {response_text}")
                return None

        target_class = llm_result.get("class")
        action       = llm_result.get("action", "none")
        reason       = llm_result.get("reason", "")

        if not target_class or action == "none":
            print(f"[LLM] No actionable target. Reason: {reason}")
            return None

        # Find the closest matching detection
        # If multiple objects of the same class, pick the highest confidence one
        candidates = [d for d in detections
                      if d["class"].lower() == target_class.lower()]
        if not candidates:
            print(f"[LLM] target '{target_class}' not in detections")
            return None

        best = max(candidates, key=lambda d: d["conf"])
        best = dict(best)  # copy
        best["action"] = action
        best["reason"] = reason
        return best


# ── Quick test when run directly ──────────────────────────────────────────────
if __name__ == "__main__":
    selector = LLMTargetSelector()
    test_detections = [
        {"class": "bottle", "x":  0.15, "y": -0.05, "z": 0.40, "conf": 0.92},
        {"class": "cup",    "x": -0.10, "y":  0.02, "z": 0.35, "conf": 0.81},
        {"class": "person", "x":  0.0,  "y":  0.20, "z": 1.20, "conf": 0.96},
    ]
    for cmd in [
        "pick up the bottle",
        "grab the drink please",
        "move the cup to the left",
        "point at the person",
        "pick up the person",   # should refuse
        "give me the keyboard", # not in scene
    ]:
        print(f"\nCommand: {cmd}")
        result = selector.select(cmd, test_detections)
        if result:
            print(f"  → {result['action']} {result['class']} at "
                  f"({result['x']:+.2f}, {result['y']:+.2f}, {result['z']:.2f})")
            print(f"    reason: {result['reason']}")
        else:
            print(f"  → no action")