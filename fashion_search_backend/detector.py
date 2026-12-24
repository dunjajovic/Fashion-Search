"""Detekcija odevnih predmeta pomocu YOLO modela (ultralytics)."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .categories import to_group
from .utils import ultra_device

#u objektu ove klase se cuvaju osobine detektovanog komada
@dataclass
class Detection:
    label: str                      #naziv klase komada
    group: str                      #grupa kojoj pripada
    conf: float                     #sigurnost od 0 do 1
    box: tuple[int, int, int, int]  #pravougaonik (x1, y1, x2, y2)
    parts : int = 1                 #iz koliko detekcija je spojeno


class ClothingDetector:
    def __init__(self, weights: str, conf: float = 0.25, iou: float = 0.6, agnostic_nms: bool = False, device: str | None = None):
        from ultralytics import YOLO

        if not Path(weights).exists():
            raise FileNotFoundError(f"YOLO tezine '{weights}' ne postoje.")

        self.model = YOLO(weights)
        self.conf, self.iou, self.agnostic = conf, iou, agnostic_nms
        self.device = ultra_device(device)

    #dobije se lista informacija o prepoznatim komadima
    def detect(self, image_bgr: np.ndarray, max_items: int = 10) -> list[Detection]:
        result = self.model.predict(image_bgr, conf=self.conf, iou=self.iou, agnostic_nms=self.agnostic, device=self.device, verbose=False,)[0]

        height, width = image_bgr.shape[:2]
        detections = []

        for row in result.boxes.data.cpu().numpy():
            x1, y1, x2, y2, confidence, class_id = row

            x1 = max(0, int(round(float(x1))))
            y1 = max(0, int(round(float(y1))))
            x2 = min(width, int(round(float(x2))))
            y2 = min(height, int(round(float(y2))))

            if x2 - x1 < 8 or y2 - y1 < 8:
                continue

            label = result.names[int(class_id)]
            detections.append(Detection(label, to_group(label), float(confidence), (x1, y1, x2, y2)))

        detections.sort(key=lambda d: d.conf, reverse=True)
        return detections[:max_items]
