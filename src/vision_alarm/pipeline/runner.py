"""Dual-thread capture + inference runner with LatestFrameBuffer (drop-oldest backpressure)."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import pathlib
import sys
import threading
import time
from typing import Any, Optional

ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))


@dataclass
class FramePacket:
    frame: Any
    captured_at: float


class LatestFrameBuffer:
    """Single-slot overwrite buffer so inference always processes the newest camera frame."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)
        self._latest: Optional[FramePacket] = None
        self._closed = False
        self.dropped_count = 0

    def put(self, packet: FramePacket) -> None:
        with self._cond:
            if self._latest is not None:
                self.dropped_count += 1
            self._latest = packet
            self._cond.notify()

    def get(self, timeout: float = 0.2) -> Optional[FramePacket]:
        with self._cond:
            if self._latest is None and not self._closed:
                self._cond.wait(timeout=timeout)
            if self._latest is None:
                return None
            pkt = self._latest
            self._latest = None
            return pkt

    def close(self) -> None:
        with self._cond:
            self._closed = True
            self._cond.notify_all()


def run_pipeline(
    camera,
    detector,
    alarm,
    max_frames: int = 20,
) -> dict[str, Any]:
    """Run capture thread + inference/alarm thread and return throughput & latency metrics."""
    buffer = LatestFrameBuffer()
    stop_event = threading.Event()
    stats = {
        "captured": 0,
        "processed": 0,
        "alarms_triggered": 0,
        "max_latency_ms": 0.0,
        "avg_fps": 0.0,
    }
    t_start = time.perf_counter()

    def capture_worker() -> None:
        try:
            while not stop_event.is_set() and stats["captured"] < max_frames:
                frame = camera.get_frame_bgr()
                if frame is None:
                    break
                stats["captured"] += 1
                buffer.put(FramePacket(frame=frame, captured_at=time.perf_counter()))
        finally:
            buffer.close()

    def inference_worker() -> None:
        while True:
            pkt = buffer.get(timeout=0.2)
            if pkt is None:
                if stop_event.is_set() or buffer._closed:
                    break
                continue
            detections = detector.detect(pkt.frame)
            triggered = alarm.update(len(detections) > 0)
            latency_ms = (time.perf_counter() - pkt.captured_at) * 1000.0
            stats["processed"] += 1
            stats["max_latency_ms"] = max(stats["max_latency_ms"], latency_ms)
            if triggered:
                stats["alarms_triggered"] += 1
                print(f"[ALARM] 检出异常 {detections[0].label} (conf={detections[0].confidence:.2f}), 延迟={latency_ms:.1f}ms")

    t_cap = threading.Thread(target=capture_worker, daemon=True)
    t_inf = threading.Thread(target=inference_worker, daemon=True)
    t_cap.start()
    t_inf.start()
    t_cap.join(timeout=15.0)
    stop_event.set()
    t_inf.join(timeout=5.0)

    elapsed = max(1e-6, time.perf_counter() - t_start)
    stats["avg_fps"] = round(stats["processed"] / elapsed, 2)
    stats["max_latency_ms"] = round(stats["max_latency_ms"], 2)
    stats["dropped_frames"] = buffer.dropped_count
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="Industrial Vision & Serial Alarm Runner")
    parser.add_argument("--mock", action="store_true", help="Run hardware-free mock pipeline")
    parser.add_argument("--max-frames", type=int, default=12)
    parser.add_argument("--weights", default="weights/best.pt")
    parser.add_argument("--serial-port", default="COM3")
    parser.add_argument("--mvs-path", default=None)
    args = parser.parse_args()

    from vision_alarm.alarm.serial_alarm import SerialAlarmController

    if args.mock:
        from vision_alarm.camera.mock_camera import MockCamera
        from vision_alarm.detector.yolo_detector import MockDetector

        cam = MockCamera(fps=30.0)
        det = MockDetector()
        alarm = SerialAlarmController(dry_run=True, window_size=3, min_hits=2, cooldown_sec=1.0)
    else:
        from vision_alarm.camera.hk_camera import HKCamera
        from vision_alarm.detector.yolo_detector import YoloDetector

        cam = HKCamera(mvs_import_path=args.mvs_path)
        det = YoloDetector(weights_path=args.weights)
        alarm = SerialAlarmController(port=args.serial_port, dry_run=False)

    try:
        summary = run_pipeline(cam, det, alarm, max_frames=args.max_frames)
        print("Pipeline summary:", summary)
    finally:
        cam.close()
        alarm.close()


if __name__ == "__main__":
    main()
