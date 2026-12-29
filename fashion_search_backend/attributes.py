"""Pravljenje tekstualnog upita za internet pretragu: [boja] + [naziv predmeta] (+ pol)."""
from __future__ import annotations

import cv2
import numpy as np

QUERY_NAMES = {
    "shirt, blouse": "shirt",
    "top, t-shirt, sweatshirt": "t-shirt",
    "sweater": "sweater",
    "cardigan": "cardigan",
    "jacket": "jacket",
    "vest": "vest",
    "pants": "pants",
    "shorts": "shorts",
    "skirt": "skirt",
    "coat": "coat",
    "dress": "dress",
    "jumpsuit": "jumpsuit",
    "cape": "cape",
    "glasses": "sunglasses",
    "hat": "hat",
    "headband, head covering, hair accessory": "headband",
    "tie": "tie",
    "glove": "gloves",
    "watch": "watch",
    "belt": "belt",
    "leg warmer": "leg warmers",
    "tights, stockings": "tights",
    "sock": "socks",
    "shoe": "shoes",
    "bag, wallet": "bag",
    "scarf": "scarf",
    "umbrella": "umbrella",
    "short sleeve top": "short sleeve t-shirt",
    "long sleeve top": "long sleeve top",
    "short sleeve outwear": "jacket",
    "long sleeve outwear": "jacket",
    "sling": "camisole top",
    "trousers": "trousers",
    "short sleeve dress": "short sleeve dress",
    "long sleeve dress": "long sleeve dress",
    "vest dress": "sleeveless dress",
    "sling dress": "slip dress",
}

def clean_label(label: str) -> str:
    key = label.lower().strip()
    return QUERY_NAMES.get(key, key.split(",")[0].strip())

COLORS = [
    ("black", (20, 20, 20)),
    ("gray", (75, 75, 75)),
    ("gray", (130, 130, 130)),
    ("gray", (190, 190, 190)),
    ("white", (245, 245, 245)),
    ("red", (200, 30, 40)),
    ("burgundy", (100, 20, 35)),
    ("pink", (245, 160, 190)),
    ("pink", (240, 80, 160)),
    ("orange", (240, 130, 30)),
    ("yellow", (240, 210, 50)),
    ("beige", (215, 190, 155)),
    ("brown", (110, 70, 40)),
    ("green", (50, 130, 60)),
    ("green", (30, 70, 45)),
    ("green", (160, 215, 170)),
    ("olive", (105, 105, 50)),
    ("teal", (0, 128, 128)),
    ("light blue", (165, 200, 230)),
    ("blue", (50, 90, 180)),
    ("navy", (25, 35, 75)),
    ("purple", (110, 50, 150)),
    ("purple", (190, 165, 220)),
]

#rgb u lab
def to_lab(r, g, b) -> np.ndarray:
    pixel = np.float32([[[r, g, b]]])/255
    return cv2.cvtColor(pixel, cv2.COLOR_RGB2LAB)[0,0]

COLORS_LAB = [(name, to_lab(*rgb)) for name, rgb in COLORS]

#poredi udaljenosy izmedju boja
def color_name(r: int, g: int, b: int) -> str:
    lab = to_lab(r, g, b)
    name, _ = min(COLORS_LAB, key=lambda color: np.linalg.norm(lab - color[1]))
    return name

#uzme piksele komada, podeli ih u max 3 grupe po boji i vrati naziv najvece grupe
def dominant_color_name(image_bgr: np.ndarray, mask: np.ndarray | None, box) -> str:
    if mask is not None and mask.any():
        pixels = image_bgr[mask]
    else:
        x1, y1, x2, y2 = box
        w = x2 - x1
        h = y2 - y1
        quarter_w = w // 4
        quarter_h = h // 4

        pixels = image_bgr[y1 + quarter_h:y2 - quarter_h, x1 + quarter_w:x2 - quarter_w].reshape(-1, 3)

    if len(pixels) == 0:
        return ""

    if len(pixels) > 5000:
        chosen = np.random.RandomState(0).choice(len(pixels), 5000, replace=False)
        pixels = pixels[chosen]
    data = pixels.astype(np.float32)

    k = min(3, len(data))

    #kmeans alg da podelimo piksele u grupe prema slicnosti boja, pomeramo centre
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 1.0)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    counts = np.bincount(labels.ravel())
    biggest = counts.argmax()

    b, g, r = centers[biggest]
    return color_name(int(r), int(g), int(b))

def build_query(label: str, color: str = "", gender: str | None = None) -> str:
    return " ".join(p for p in (color, clean_label(label), gender) if p)