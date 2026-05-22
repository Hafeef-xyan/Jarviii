"""
vision/describer.py

PURPOSE:
  Calls Ollama's multimodal LLaVA endpoint to generate a natural language
  scene description from a webcam frame + YOLO detection context hints.

  No model weights loaded here — all inference runs through the existing
  Ollama daemon at http://localhost:11434.

PUBLIC API:
  desc = SceneDescriber()
  text = desc.describe(frame, detections)          → str
  text = desc.describe_text_only(detections)       → str  (fallback, no LLaVA)
  desc.is_available()                              → bool

NEVER RAISES — all errors logged and return a graceful fallback string.
"""

import base64
import json
import time
from typing import Optional

from config.settings import VISION_CONFIG, LLM_CONFIG
from utils.logger import setup_logger

logger = setup_logger(__name__)

# ── Prompt template ───────────────────────────────────────────────────────────

_DESCRIBE_PROMPT = """You are Jarvis, an AI assistant with vision capabilities.
You are looking at a live webcam frame.

Object detection pre-analysis found these objects: {detections}

Describe what you see in 2–3 concise sentences. Be specific and natural.
Focus on what is most interesting or relevant. Do not list objects robotically."""

_DESCRIBE_PROMPT_NO_DETECTIONS = """You are Jarvis, an AI assistant with vision capabilities.
You are looking at a live webcam frame.

Describe what you see in 2–3 concise sentences. Be specific and natural."""


class SceneDescriber:
    """
    LLaVA scene describer — uses Ollama's /api/generate with image payload.

    Availability is checked once at init via the Ollama model list API.
    If LLaVA is unavailable, describe() falls back to describe_text_only().
    """

    def __init__(self):
        self._base_url    = LLM_CONFIG.get("base_url", "http://localhost:11434")
        self._llava_model = VISION_CONFIG.get("llava_model", "llava:7b")
        self._llava_ok    = False
        self._check_llava()

    def _check_llava(self) -> None:
        """
        Calls GET /api/tags to see if the LLaVA model is available.
        Logs a clear warning if not found (user needs to: ollama pull llava:7b).
        """
        try:
            import requests
            resp = requests.get(
                f"{self._base_url}/api/tags",
                timeout = 5,
            )
            if resp.status_code == 200:
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                if any(self._llava_model in m for m in models):
                    self._llava_ok = True
                    logger.info(
                        f"[SceneDescriber] LLaVA model '{self._llava_model}' available ✅"
                    )
                else:
                    logger.warning(
                        f"[SceneDescriber] LLaVA model '{self._llava_model}' NOT found "
                        f"in Ollama. Run: ollama pull {self._llava_model}. "
                        f"Falling back to text-only descriptions."
                    )
            else:
                logger.warning(
                    f"[SceneDescriber] Ollama API responded {resp.status_code} "
                    f"— assuming LLaVA unavailable."
                )
        except Exception as e:
            logger.warning(
                f"[SceneDescriber] Could not reach Ollama to check LLaVA: {e}. "
                f"Text-only fallback will be used."
            )

    # ── Public API ────────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """Returns True if LLaVA is confirmed available in Ollama."""
        return self._llava_ok

    def describe(
        self,
        frame     : "np.ndarray",
        detections: list[dict],
    ) -> str:
        """
        Sends the frame + detection context to LLaVA and returns a scene description.

        If LLaVA is unavailable or any step fails, falls back to describe_text_only().

        Args:
            frame      : BGR numpy array from CameraManager.
            detections : Output of ObjectDetector.detect().

        Returns:
            Natural language scene description string.
        """
        if not self._llava_ok or frame is None:
            return self.describe_text_only(detections)

        t0 = time.perf_counter()

        try:
            import cv2
            import requests

            # ── Step 1: Encode frame as base64 JPEG ──────────────────────────
            ret, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if not ret:
                logger.warning("[SceneDescriber] cv2.imencode failed.")
                return self.describe_text_only(detections)

            img_b64 = base64.b64encode(buf.tobytes()).decode("utf-8")

            # ── Step 2: Build prompt with detection context ───────────────────
            det_summary = _format_for_prompt(detections)
            if det_summary:
                prompt = _DESCRIBE_PROMPT.format(detections=det_summary)
            else:
                prompt = _DESCRIBE_PROMPT_NO_DETECTIONS

            # ── Step 3: POST to Ollama /api/generate with image ───────────────
            payload = {
                "model":  self._llava_model,
                "prompt": prompt,
                "images": [img_b64],
                "stream": True,
            }

            response_parts = []
            with requests.post(
                f"{self._base_url}/api/generate",
                json    = payload,
                timeout = 30,
                stream  = True,
            ) as resp:
                if resp.status_code != 200:
                    logger.warning(
                        f"[SceneDescriber] Ollama returned {resp.status_code}."
                    )
                    return self.describe_text_only(detections)

                for line in resp.iter_lines():
                    if not line:
                        continue
                    try:
                        chunk = json.loads(line)
                        part  = chunk.get("response", "")
                        if part:
                            response_parts.append(part)
                        if chunk.get("done", False):
                            break
                    except json.JSONDecodeError:
                        continue

            result  = "".join(response_parts).strip()
            elapsed = time.perf_counter() - t0
            logger.info(
                f"[SceneDescriber] LLaVA describe: {elapsed:.2f}s "
                f"| response_len={len(result)}"
            )
            return result if result else self.describe_text_only(detections)

        except Exception as e:
            logger.error(f"[SceneDescriber] describe() error: {e}")
            return self.describe_text_only(detections)

    def describe_text_only(self, detections: list[dict]) -> str:
        """
        Text-only fallback — builds a natural sentence from YOLO detections
        without needing LLaVA or a camera image.

        Returns a graceful "Vision unavailable" message if detections are
        also empty.

        Args:
            detections : Output of ObjectDetector.detect().
        """
        if not detections:
            return "Vision unavailable: no objects detected and LLaVA is not running."

        det_str = _format_for_prompt(detections)
        return (
            f"Based on object detection (no visual description available), "
            f"I can see: {det_str}."
        )


# ── Private helpers ───────────────────────────────────────────────────────────

def _format_for_prompt(detections: list[dict]) -> str:
    """Formats detections for injection into the LLaVA prompt."""
    if not detections:
        return ""
    return ", ".join(
        f"{d['label'].title()} ({d['confidence']:.2f})"
        for d in detections
    )
