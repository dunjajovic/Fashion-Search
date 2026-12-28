import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2

from fashion_search_backend.detector import ClothingDetector
from fashion_search_backend.utils import decode_image

img_bytes = (ROOT / "test_data" / "examples" / "example8.png").read_bytes()
img = decode_image(img_bytes)

detektovano = ClothingDetector(str(ROOT / "weights" / "clothing.pt")).detect(img)
print("Broj pronadjenih komada:", len(detektovano))

for i, d in enumerate(detektovano, 1):
    print(i, d.label, round(d.conf, 2), d.box)
    x1, y1, x2, y2 = d.box

    color = (1,1,1)
    py = 0
    match (i - 1) % 3:
        case 0:
            color = (0, 0, 255)
            py = 25
        case 1:
            color = (0, 255, 0)
            py = -25
        case 2:
            color = (255, 0, 0)
            py = 0

    cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)
    cv2.putText(img, d.label, (x1, y1 + py), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

cv2.imwrite(str(ROOT / "test_data" / "yolo_rez.jpg"), img)


