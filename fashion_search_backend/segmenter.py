"""Segmentacija pronadjenih predmeta pomocu SAM 2 (preko ultralytics-a).
Bounding box iz YOLO-a se koristi kao 'prompt' za SAM 2."""
from __future__ import annotations

import warnings

import cv2
import numpy as np

from .utils import ultra_device

#napravi se maska oblika pravoigaonika, True je gde je YOLO odredio okvirni pravougaonik komada (ovo se koristi ako necemo seg)
def box_mask(shape, box) -> np.ndarray:
    m = np.zeros(shape[:2], dtype=bool)
    x1, y1, x2, y2 = box
    m[y1:y2, x1:x2] = True
    return m

#maska se popravi tako da nema rupice ili tacke okolo, i zadrze se svi delovi koji imaju bar 15% velicine najveceg
def clean_mask(mask: np.ndarray, min_part: float = 0.15) -> np.ndarray:
    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return mask
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = [i + 1 for i, a in enumerate(areas) if a >= min_part * areas.max()]
    return np.isin(labels, keep)


#slika se oboji u belo, na pikselima gde je maska koja je napravljena True ostane iz originalne slike odevni predmet i vrati se prosireni pravoigaonik
def masked_crop(image: np.ndarray, mask: np.ndarray | None, box, pad: float = 0.04, bg: int = 255) -> np.ndarray:
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    px, py = int((x2 - x1) * pad), int((y2 - y1) * pad)
    x1, y1, x2, y2 = max(0, x1 - px), max(0, y1 - py), min(w, x2 + px), min(h, y2 + py)
    if mask is None:
        return image[y1:y2, x1:x2].copy()
    out = np.full_like(image, bg)
    out[mask] = image[mask]
    return out[y1:y2, x1:x2]

class Segmenter:
    def __init__(self, weights: str = "sam2.1_b.pt", device: str | None = None):
        from ultralytics import SAM

        self.model = SAM(weights)
        self.device = ultra_device(device)

    def segment(self, image_bgr: np.ndarray, boxes: list[tuple[int, int, int, int]]) -> list[np.ndarray]:
        h, w = image_bgr.shape[:2]
        fallback = [box_mask(image_bgr.shape, b) for b in boxes] #rezervne maske

        if not boxes:
            return []

        try:
            res = self.model.predict(image_bgr, bboxes=[[float(v) for v in b] for b in boxes], device=self.device, verbose=False,)
            data = res[0].masks.data.cpu().numpy()
        except Exception as e:
            warnings.warn(f"SAM 2 segmentacija nije uspela ({e}). Koriste se pravougaone maske.")
            return fallback

        masks = []
        for i, b in enumerate(boxes):
            if i >= len(data):
                masks.append(fallback[i])
                continue

            m = data[i] > 0.5 #vece 0d 0.5 postaje True, ostalo False

            if m.shape != (h, w):
                m = cv2.resize(m.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST).astype(bool)

            m = clean_mask(m)
            box_area = (b[2] - b[0]) * (b[3] - b[1])
            masks.append(m if m.sum() >= 0.05 * box_area else fallback[i]) #ako je maska premala mozda nije izdvojen komad, m.sum sabere koliko ima true u maski
        return masks