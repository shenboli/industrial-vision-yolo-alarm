"""YOLOv8 inference wrapper plus hardware-free MockDetector."""

from __future__ import annotations

from dataclasses import dataclass
from typing import List


@dataclass
class Detection:
    label: str
    confidence: float
    box_xyxy: tuple[float, float, float, float]


class YoloDetector:
    """Ultralytics YOLOv8 detector wrapper."""

    def __init__(self, weights_path: str, conf: float = 0.35, imgsz: int = 960) -> None:
        from ultralytics import YOLO

        self.model = YOLO(weights_path)
        self.conf = conf
        self.imgsz = imgsz

    def detect(self, frame_bgr) -> List[Detection]:
        results = self.model.predict(frame_bgr, conf=self.conf, imgsz=self.imgsz, verbose=False)
        detections: List[Detection] = []
        if not results:
            return detections
        r0 = results[0]
        names = r0.names or {}
        for box in r0.boxes:
            cls_id = int(box.cls[0])
            score = float(box.conf[0])
            coords = tuple(float(v) for v in box.xyxy[0].tolist())
            detections.append(Detection(label=str(names.get(cls_id, cls_id)), confidence=score, box_xyxy=coords))  # type: ignore[arg-type]
        return detections


class MockDetector:
    """Simulates YOLOv8 detections on MockFrame objects for offline pipeline tests."""

    def detect(self, frame) -> List[Detection]:
        if getattr(frame, "anomaly_hint", False):
            return [Detection(label="坑槽", confidence=0.86, box_xyxy=(120.0, 200.0, 310.0, 340.0))]
        return []
