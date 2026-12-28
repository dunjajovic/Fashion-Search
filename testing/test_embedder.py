import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fashion_search_backend.embedder import FashionEmbedder
from fashion_search_backend.utils import bgr_to_pil, decode_image

img = decode_image((ROOT / "test_data" / "examples" / "example8.png").read_bytes())
img = bgr_to_pil(img)

img2 = decode_image((ROOT / "test_data" / "isecak_2.png").read_bytes())
img2 = bgr_to_pil(img2)

embedder = FashionEmbedder()
vector = embedder.embed_images([img, img2])
print("Dimenzija vektora:", vector.shape)

texts = ["a photo of a skirt", "a photo of a jacket", "a photo of a pants"]
scores = embedder.embed_texts(texts) @ vector[0]
scores2 = embedder.embed_texts(texts) @ vector[1]

print("---example8---")
for text, score in zip(texts, scores):
    print(text, round(float(score), 3))

print("---isecak_1---")
for text, score in zip(texts, scores2):
    print(text, round(float(score), 3))