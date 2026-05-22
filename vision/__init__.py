"""
vision/__init__.py

PURPOSE:
  Exposes VisionPipeline — the single public interface for the entire
  3-stage vision system (Capture → Detect → Describe).

  All heavy imports (cv2, ultralytics, requests) happen inside this module
  only when VisionPipeline is actually instantiated — never at import time.

PUBLIC API:
  from vision import VisionPipeline
  vp   = VisionPipeline()
  text = vp.look()          → str
  ok   = vp.is_available()  → bool

The tool_registry.py creates a new VisionPipeline() per tool call to keep
the tool function self-contained and lazy.
"""

import time
from utils.logger import setup_logger

logger = setup_logger(__name__)


class VisionPipeline:
    """
    Composes CameraManager + ObjectDetector + SceneDescriber into a single
    look() call.

    All sub-components are instantiated lazily inside __init__ so the class
    itself can be imported with zero cost.

    Fail-safe: if any layer fails to initialise, look() returns a graceful
    error string instead of raising.
    """

    def __init__(self):
        self._camera   = None
        self._detector = None
        self._describer = None
        self._init_error: str = ""
        self._setup()

    def _setup(self) -> None:
        try:
            from vision.camera   import CameraManager
            from vision.detector import ObjectDetector
            from vision.describer import SceneDescriber

            self._camera    = CameraManager()
            self._detector  = ObjectDetector()
            self._describer = SceneDescriber()

            if not self._camera.is_available():
                self._init_error = "camera not accessible"
                logger.warning("[VisionPipeline] Camera unavailable.")
            elif not self._detector.is_ready():
                self._init_error = "YOLO model failed to load"
                logger.warning("[VisionPipeline] Detector not ready.")
            else:
                logger.info("[VisionPipeline] All components ready ✅")

        except Exception as e:
            self._init_error = str(e)
            logger.error(f"[VisionPipeline] Setup error: {e}")

    # ── Public API ────────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """
        Returns True only if camera + YOLO are both initialised successfully.
        LLaVA unavailability is not treated as a hard failure — look() will
        still return text-only detection results.
        """
        return (
            self._camera   is not None
            and self._detector  is not None
            and self._describer is not None
            and self._camera.is_available()
            and self._detector.is_ready()
        )

    def look(self) -> str:
        """
        Full 3-stage pipeline:
          1. Capture a frame from the webcam.
          2. Run YOLOv8 object detection.
          3. Send frame + detections to LLaVA for scene description.

        Returns:
            Natural language description of what the camera sees,
            or a graceful error message if any stage fails.
        """
        t0 = time.perf_counter()

        # ── Guard: pipeline not ready ─────────────────────────────────────────
        if not self.is_available():
            reason = self._init_error or "unknown initialisation error"
            msg    = f"Vision unavailable: {reason}."
            logger.warning(f"[VisionPipeline] look() blocked — {reason}")
            return msg

        # ── Stage 1: Capture frame ────────────────────────────────────────────
        frame = self._camera.capture_frame()
        if frame is None:
            return "Vision unavailable: could not capture a frame from the camera."

        # ── Stage 2: Detect objects ───────────────────────────────────────────
        detections = self._detector.detect(frame)
        logger.info(
            f"[VisionPipeline] Stage 2: {len(detections)} object(s) detected."
        )

        # ── Stage 3: Describe scene ───────────────────────────────────────────
        description = self._describer.describe(frame, detections)

        elapsed = time.perf_counter() - t0
        logger.info(
            f"[VisionPipeline] look() complete in {elapsed:.2f}s | "
            f"detections={len(detections)} | desc_len={len(description)}"
        )
        return description
