"""Mock camera source for hardware-free local demos and CI tests."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class MockFrame:
    frame_id: int
    width: int
    height: int
    timestamp: float
    anomaly_hint: bool = False


class MockCamera:
    """Produces synthetic frames or reads a local video file when OpenCV is installed."""

    def __init__(self, fps: float = 30.0, video_path: Optional[str] = None) -> None:
        self.fps = fps
        self.video_path = video_path
        self._frame_id = 0
        self._cap = None
        if video_path:
            import cv2

            self._cap = cv2.VideoCapture(video_path)

    def __enter__(self) -> "MockCamera":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def get_frame_bgr(self):
        time.sleep(1.0 / max(1.0, self.fps))
        self._frame_id += 1
        if self._cap is not None:
            ok, frame = self._cap.read()
            return frame if ok else None
        # Inject synthetic anomalies on frames 4, 5, 6 to exercise sliding-window confirmation.
        return MockFrame(
            frame_id=self._frame_id,
            width=960,
            height=540,
            timestamp=time.perf_counter(),
            anomaly_hint=(4 <= self._frame_id <= 6),
        )

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None
