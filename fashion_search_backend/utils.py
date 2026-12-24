#pomocne funkcije koje se koriste na vise mesta
from __future__ import annotations
import base64
import cv2
import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

#slika u bajtovima se pretvori u tabelu piksela
def decode_image(data: bytes) -> np.ndarray | None:
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)

#kod openCV je slika u formatu bgr a kod pillow je rgb, pillow treba za fashionCLIP
def bgr_to_pil(img: np.ndarray) -> Image.Image:
    return Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

#prosledjuem manju sliku u base64 formatu (tekstualna reprezetacija) tj data uri string da bih je pripremila za prikaz na interfejsu
def jpeg_data_uri(img: np.ndarray, max_side: int = 200, quality: int = 80) -> str:
    h, w = img.shape[:2]
    s = min(1.0, max_side / max(h, w))
    if s < 1.0:
        img = cv2.resize(img, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA) #smanji se slika

    success, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality]) #pretvori se u jpg bajtove sa odr kvalitetom

    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii") if success else "" #niz bajtova u base64 pa to u string

#korisnik bira ili se samo odredjuje da li ce se modeli izvrsavati na nvidia gpu, apple mps ili na cpu
def pick_device(preferred_device: str | None = None) -> str:
    if preferred_device:
        return preferred_device
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"

#kod ultranalytics cuda graficke kartice se oznacavaju rednom brojevima pa za prvu mora 0, tako da ako je izabrana cuda mora da se promeni format
def ultra_device(preferred_device: str | None = None) -> str:
    d = pick_device(preferred_device)
    return "0" if d == "cuda" else d