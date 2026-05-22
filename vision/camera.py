"""
vision/camera.py

PURPOSE:
  Lazy webcam capture manager. Camera opens only on first capture_frame() call.
  Supports both one-shot capture and push-to-queue streaming at a fixed FPS.

PUBLIC API:
  cam = CameraManager()
  frame = cam.capture_frame()             → np.ndarray (BGR) | None
  cam.start_stream(frame_queue)           → starts daemon thread
  cam.stop_stream()                       → stops stream + releases camera
  cam.release()                           → explicit cleanup
  cam.is_available()                      → bool

NEVER RAISES — all errors logged and return None / False.
"""

import queue
import threading
import time
from typing import Optional

from config.settings import VISION_CONFIG
from utils.logger import setup_logger

logger = setup_logger(__name__)


class CameraManager:
    """
    Lazy OpenCV VideoCapture wrapper.

    The camera is only opened on the first capture_frame() call so importing
    this module at startup costs zero time (no cv2.VideoCapture on import).
    """

    def __init__(self):
        self._cap         = None          # cv2.VideoCapture — opened lazily
        self._lock        = threading.Lock()
        self._stop_event  = threading.Event()
        self._stream_thread: Optional[threading.Thread] = None
        self._gpu_available = False

        self._check_gpu()

    def _check_gpu(self) -> None:
        """Log whether OpenCV CUDA preprocessing is available."""
        try:
            import cv2
            count = cv2.cuda.getCudaEnabledDeviceCount()
            if count > 0:
                self._gpu_available = True
                logger.info(f"[CameraManager] OpenCV CUDA enabled — {count} device(s).")
            else:
                logger.info("[CameraManager] OpenCV CUDA not available — using CPU preprocessing.")
        except Exception:
            logger.debug("[CameraManager] cv2.cuda not available — CPU only.")

    def _open_camera(self) -> bool:
        """
        Opens the camera if not already open.
        Returns True on success, False on failure.
        """
        if self._cap is not None and self._cap.isOpened():
            return True
        try:
            import cv2
            idx = VISION_CONFIG.get("camera_index", 0)
            cap = cv2.VideoCapture(idx)
            if not cap.isOpened():
                logger.warning(f"[CameraManager] Camera index {idx} failed to open.")
                return False
            self._cap = cap
            logger.info(f"[CameraManager] Camera index {idx} opened ✅")
            return True
        except Exception as e:
            logger.error(f"[CameraManager] _open_camera error: {e}")
            return False

    # ── Public API ────────────────────────────────────────────────────────────

    def capture_frame(self) -> Optional["np.ndarray"]:
        """
        Captures and returns a single BGR frame.
        Opens the camera on first call (lazy init).

        Returns:
            np.ndarray (H × W × 3, BGR) or None if camera unavailable.
        """
        t0 = time.perf_counter()
        with self._lock:
            if not self._open_camera():
                return None
            try:
                ret, frame = self._cap.read()
                if not ret or frame is None:
                    logger.warning("[CameraManager] capture_frame: read() returned no data.")
                    return None
                elapsed = time.perf_counter() - t0
                logger.debug(f"[CameraManager] capture_frame: {elapsed*1000:.1f}ms")
                return frame
            except Exception as e:
                logger.error(f"[CameraManager] capture_frame error: {e}")
                return None

    def start_stream(self, frame_queue: queue.Queue) -> None:
        """
        Launches a daemon thread that pushes frames into frame_queue at
        VISION_CONFIG["stream_fps"] frames per second.

        Only the latest frame is kept — if the queue is full the oldest is
        dropped to prevent unbounded backlog.

        Args:
            frame_queue : Queue to push frames into. The consumer is responsible
                          for draining it.
        """
        if self._stream_thread and self._stream_thread.is_alive():
            logger.warning("[CameraManager] start_stream: stream already running.")
            return

        self._stop_event.clear()
        fps      = VISION_CONFIG.get("stream_fps", 2)
        interval = 1.0 / max(fps, 1)

        def _stream():
            logger.info(f"[CameraManager] Stream started at {fps} FPS.")
            while not self._stop_event.is_set():
                frame = self.capture_frame()
                if frame is not None:
                    # Drop oldest frame if queue is full to avoid memory growth
                    if frame_queue.full():
                        try:
                            frame_queue.get_nowait()
                        except queue.Empty:
                            pass
                    try:
                        frame_queue.put_nowait(frame)
                    except queue.Full:
                        pass
                time.sleep(interval)
            logger.info("[CameraManager] Stream stopped.")

        self._stream_thread = threading.Thread(
            target = _stream,
            daemon = True,
            name   = "CameraStream",
        )
        self._stream_thread.start()

    def stop_stream(self) -> None:
        """Signals the stream thread to stop and releases the camera."""
        self._stop_event.set()
        if self._stream_thread:
            self._stream_thread.join(timeout=3)
        self.release()
        logger.info("[CameraManager] stop_stream: done.")

    def release(self) -> None:
        """Explicitly releases the VideoCapture resource."""
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                    logger.info("[CameraManager] Camera released.")
                except Exception as e:
                    logger.debug(f"[CameraManager] release error: {e}")
                finally:
                    self._cap = None

    def is_available(self) -> bool:
        """
        Returns True if the camera can be opened.
        Triggers a lazy open if not already done.
        """
        with self._lock:
            return self._open_camera()
