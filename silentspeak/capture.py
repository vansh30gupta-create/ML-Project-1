"""OpenCV webcam capture with FPS calculation, watchdog, and auto-reconnection."""

import logging
import time
from typing import Optional, Tuple
import cv2
import numpy as np

logger = logging.getLogger(__name__)


class WebcamCapture:
    """Manages in-memory webcam capture without saving any raw video frames."""

    def __init__(
        self,
        camera_index: int = 0,
        width: int = 640,
        height: int = 480,
        fps: int = 30,
        flip_horizontal: bool = True,
        watchdog_timeout_sec: float = 5.0,
    ) -> None:
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.flip_horizontal = flip_horizontal
        self.watchdog_timeout_sec = max(3.0, float(watchdog_timeout_sec))
        self._cap: Optional[cv2.VideoCapture] = None
        self._last_frame_time: float = 0.0
        self._prev_tick: float = 0.0
        self._measured_fps: float = 0.0

    def is_opened(self) -> bool:
        return self._cap is not None and self._cap.isOpened()

    def reset_watchdog(self) -> None:
        """Reset frame watchdog timer (call after slow model initialization)."""
        now = time.perf_counter()
        self._last_frame_time = now
        self._prev_tick = now

    def open(self) -> bool:
        if self.is_opened():
            return True
        self.close()

        cap = cv2.VideoCapture(self.camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(self.camera_index)
        if not cap.isOpened():
            cap.release()
            logger.error("Failed to open webcam at index %s.", self.camera_index)
            return False

        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        cur_w = int(round(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0))
        cur_h = int(round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0))
        if cur_w != self.width:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        if cur_h != self.height:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cur_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if cur_fps > 0.0 and abs(cur_fps - self.fps) > 1.0:
            cap.set(cv2.CAP_PROP_FPS, self.fps)

        # Warmup read to verify DirectShow stream actually delivers frames
        warm_ok = False
        for _ in range(5):
            ret, frame = cap.read()
            if ret and frame is not None and frame.size > 0:
                warm_ok = True
                break
            time.sleep(0.05)

        if not warm_ok:
            logger.warning(
                "Webcam %s opened but did not deliver a warmup frame immediately.",
                self.camera_index,
            )

        self._cap = cap
        self.reset_watchdog()
        return True

    def reopen(self) -> bool:
        """Release and reopen camera cleanly after transient disconnection."""
        logger.warning("Attempting to reconnect webcam %s...", self.camera_index)
        self.close()
        time.sleep(0.25)
        return self.open()

    def get_frame(self) -> Tuple[bool, Optional[np.ndarray]]:
        """Read a single BGR frame in memory (Section 10.2 interface)."""
        if self._cap is None or not self._cap.isOpened():
            return False, None

        try:
            ret, frame = self._cap.read()
        except Exception as exc:
            logger.error("Webcam read exception: %s", exc)
            return False, None

        now = time.perf_counter()
        if not ret or frame is None or frame.size == 0:
            return False, None

        if self.flip_horizontal:
            frame = cv2.flip(frame, 1)

        dt = now - self._prev_tick
        if dt > 0:
            inst_fps = 1.0 / dt
            self._measured_fps = (
                inst_fps
                if self._measured_fps == 0.0
                else (0.85 * self._measured_fps + 0.15 * inst_fps)
            )
        self._prev_tick = now
        self._last_frame_time = now
        return True, frame

    @property
    def measured_fps(self) -> float:
        return self._measured_fps

    def is_watchdog_expired(self) -> bool:
        if self._cap is None:
            return False
        return (time.perf_counter() - self._last_frame_time) > self.watchdog_timeout_sec

    def close(self) -> None:
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception as exc:
                logger.warning("Error releasing webcam: %s", exc)
            self._cap = None
        self._measured_fps = 0.0


def get_frame(camera_index: int = 0) -> Optional[np.ndarray]:
    """Single-shot convenience wrapper matching Section 10.2 snapshot."""
    cam = WebcamCapture(camera_index=camera_index)
    if not cam.open():
        return None
    try:
        ok, frame = cam.get_frame()
        return frame if ok else None
    finally:
        cam.close()
