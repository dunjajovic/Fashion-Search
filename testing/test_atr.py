import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fashion_search_backend.attributes import build_query, color_name, dominant_color_name
from fashion_search_backend.detector import ClothingDetector
from fashion_search_backend.merge import clean_detections
from fashion_search_backend.segmenter import Segmenter
from fashion_search_backend.utils import decode_image

print("---boje i upiti---")
print(color_name(210, 180, 140), "-> treba beige")
print(color_name(255, 192, 203), "-> treba pink")
print(color_name(80, 110, 160), "-> treba blue")
print(build_query("shirt, blouse", "white"), "-> treba white shirt")
print(build_query("pants", "blue", "women"), "-> treba blue pants women")

print("---example7---")
img = decode_image((ROOT / "test_data" / "examples" / "example7.png").read_bytes())
dets = ClothingDetector(str(ROOT / "weights" / "clothing.pt")).detect(img)
masks = Segmenter(str(ROOT / "weights" / "sam2.1_b.pt")).segment(img, [d.box for d in dets])
dets, masks = clean_detections(img.shape, dets, masks)

for i, (d, m) in enumerate(zip(dets, masks), 1):
    color = dominant_color_name(img, m, d.box)
    print(i, d.label, "| boja:", color, "| upit:", build_query(d.label, color))