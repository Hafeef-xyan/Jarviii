"""
vision/detector.py

PURPOSE:
  YOLOv8 Small object detection — runs on GPU (CUDA) with CPU fallback.
  ultralytics is imported lazily so the module loads instantly at import time.

PUBLIC API:
  det = ObjectDetector()
  detections = det.detect(frame)              → list[dict]
  annotated  = det.draw_boxes(frame, dets)    → np.ndarray
  summary    = det.format_detections(dets)    → str  (for prompt injection)
  det.is_ready()                              → bool

Each detection dict:
  {"label": str, "confidence": float, "bbox": [x1, y1, x2, y2]}

NEVER RAISES — all errors logged and return []/None/"".
"""

import time
from typing import Optional

from config.settings import VISION_CONFIG
from utils.logger import setup_logger

logger = setup_logger(__name__)


class ObjectDetector:
    """
    YOLOv8 Small detector with lazy model loading.

    ultralytics.YOLO is imported inside __init__ so the module itself
    costs nothing at import time.
    """

    def __init__(self):
        self._model  = None
        self._device = None
        self._ready  = False
        self._load_model()

    def _load_model(self) -> None:
        """
        Loads YOLOv8 model onto the configured device.
        Falls back to CPU if CUDA is requested but unavailable.
        """
        try:
            from ultralytics import YOLO

            model_name = VISION_CONFIG.get("yolo_model", "yolov8s.pt")
            preferred  = VISION_CONFIG.get("yolo_device", "cuda")

            # Resolve actual device
            try:
                import torch
                device = preferred if (preferred == "cpu" or torch.cuda.is_available()) else "cpu"
            except ImportError:
                device = "cpu"

            if device != preferred:
                logger.warning(
                    f"[ObjectDetector] CUDA requested but unavailable — "
                    f"falling back to CPU."
                )

            model = YOLO(model_name)
            model.to(device)

            self._model  = model
            self._device = device
            self._ready  = True
            logger.info(
                f"[ObjectDetector] YOLOv8 loaded ✅ "
                f"model={model_name!r} device={device!r}"
            )
        except ImportError:
            logger.error(
                "[ObjectDetector] ultralytics not installed. "
                "Run: pip install ultralytics"
            )
        except Exception as e:
            logger.error(f"[ObjectDetector] Model load error: {e}")

    # ── Public API ────────────────────────────────────────────────────────────

    def is_ready(self) -> bool:
        """Returns True if the YOLO model loaded successfully."""
        return self._ready

    def detect(self, frame: "np.ndarray") -> list[dict]:
        """
        Runs YOLO inference on a single BGR frame.

        Args:
            frame : BGR numpy array from CameraManager.capture_frame().

        Returns:
            List of detection dicts, filtered by confidence_threshold.
            Sorted by confidence descending.
            Returns [] on any failure.
        """
        if not self._ready or self._model is None:
            logger.warning("[ObjectDetector] detect() called but model not ready.")
            return []

        if frame is None:
            return []

        t0 = time.perf_counter()
        threshold = VISION_CONFIG.get("confidence_threshold", 0.45)

        try:
            # verbose=False suppresses per-frame console output
            results = self._model(frame, verbose=False)
            elapsed = time.perf_counter() - t0
            logger.info(f"[ObjectDetector] YOLO inference: {elapsed*1000:.1f}ms")

            detections = []
            for result in results:
                boxes = result.boxes
                if boxes is None:
                    continue
                for box in boxes:
                    conf  = float(box.conf[0])
                    if conf < threshold:
                        continue
                    cls   = int(box.cls[0])
                    label = self._model.names.get(cls, str(cls))
                    xyxy  = box.xyxy[0].tolist()
                    detections.append({
                        "label":      label,
                        "confidence": round(conf, 3),
                        "bbox":       [int(v) for v in xyxy],
                    })

            # Sort highest confidence first
            detections.sort(key=lambda d: d["confidence"], reverse=True)
            logger.debug(
                f"[ObjectDetector] {len(detections)} detection(s) above "
                f"threshold={threshold}"
            )
            return detections

        except Exception as e:
            logger.error(f"[ObjectDetector] detect() error: {e}")
            return []

    def draw_boxes(
        self,
        frame    : "np.ndarray",
        detections: list[dict],
    ) -> "np.ndarray":
        """
        Draws labeled bounding boxes on the frame for debug/display.

        Args:
            frame      : BGR numpy array (original — not mutated).
            detections : Output of detect().

        Returns:
            Annotated copy of the frame.
        """
        if frame is None:
            return frame
        try:
            import cv2
            import numpy as np

            annotated = frame.copy()
            for det in detections:
                x1, y1, x2, y2 = det["bbox"]
                label = f"{det['label']} {det['confidence']:.2f}"
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    annotated, label, (x1, max(y1 - 8, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                )
            return annotated
        except Exception as e:
            logger.error(f"[ObjectDetector] draw_boxes error: {e}")
            return frame

    def format_detections(self, detections: list[dict]) -> str:
        """
        Returns a human-readable comma-separated summary of detections.

        Example output:
            "Person (0.91), Laptop (0.87), Coffee cup (0.73)"

        Returns "" if detections is empty.

        Args:
            detections : Output of detect().
        """
        if not detections:
            return ""
        parts = [
            f"{d['label'].title()} ({d['confidence']:.2f})"
            for d in detections
        ]
        return ", ".join(parts)
