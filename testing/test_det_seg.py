import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from fashion_search_backend.detector import ClothingDetector
from fashion_search_backend.segmenter import Segmenter, masked_crop
from fashion_search_backend.utils import decode_image
from fashion_search_backend.merge import clean_detections

img = decode_image((ROOT / "test_data" / "examples" / "example7.png").read_bytes())
dets = ClothingDetector(str(ROOT / "weights" / "clothing.pt")).detect(img)
masks = Segmenter(str(ROOT / "weights" / "sam2.1_b.pt")).segment(img, [d.box for d in dets])

dets, masks = clean_detections(img.shape, dets, masks)

for i, (d, m) in enumerate(zip(dets, masks), 1):
    print(i, d.label, round(d.conf, 2))
    cv2.imwrite(str(ROOT / "test_data" / f"isecak_{i}.png"), masked_crop(img, m, d.box))