import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image

from fashion_search_backend.embedder import FashionEmbedder
from fashion_search_backend.index import CatalogIndex, build_catalog_index

CATALOG = ROOT / "test_data" / "test_catalog"
INDEX = ROOT / "test_data" / "test_index"

embedder = FashionEmbedder()

n = build_catalog_index(str(CATALOG), str(INDEX), embedder)
print("Indeksirano slika:", n)

catalog = CatalogIndex(INDEX)
print("Grupe:", dict(Counter(item["group"] for item in catalog.items)))

def print_hits(title, hits):
    print(title)
    for hit in hits:
        print("  ", round(hit["score"], 3), hit["group"], hit["rel_path"])

for name in ["dress/dress7.png", "pants/pants1.png"]:
    img = Image.open(CATALOG / name).convert("RGB")
    vector = embedder.embed_images([img])[0]
    for item in catalog.items:
        if item["path"] == name:
            group = item["group"]
            break

    print(f"\n--- {name} ---")
    print_hits("Bez grupe:", catalog.search(vector, k=5, min_score=0.59))
    print_hits(f"Samo grupa '{group}':", catalog.search(vector, k=5, group=group, min_score=0.59))
