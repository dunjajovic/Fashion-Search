"""Izgradnja i pretraga FAISS indeksa kataloga."""
from __future__ import annotations

import csv
import json
import warnings
from pathlib import Path

import faiss
import numpy as np
from PIL import Image
from tqdm import tqdm

from .categories import GROUP_PROMPTS, GROUPS, to_group
from .embedder import FashionEmbedder
from .utils import IMG_EXT

#prikuplja putanje do svih slika u katalogu i njihove kategorije, ako ima CSV dat uzme iz nje kategoriju, ako ne na osnovu podfoldera, ako ne i to onda FashionCLIP radi zero-shot
def collect_catalog(root: Path, metadata_csv: str | None = None) -> list[dict]:
    meta_map = {}
    if metadata_csv:
        with open(metadata_csv, newline="", encoding ="utf-8") as f:
            for row in csv.DictReader(f):
                meta_map[Path(row["path"]).as_posix()] = row["category"]

    items = []
    for p in sorted(root.rglob("*")):
        if p.suffix.lower() not in IMG_EXT:
            continue

        rel = p.relative_to(root)
        category = meta_map.get(rel.as_posix())

        if not category and len(rel.parts) > 1:
            category = rel.parts[0]

        items.append({"path": rel.as_posix(), "category": category})

    return items

#pravi listu ucitanih slika i vraca i recnike koji daju info o tim slikama
def load_batch(root: Path, batch: list[dict]) -> tuple[list, list[dict]]:
    imgs = []
    ok = []

    for item in batch:
        try:
            imgs.append(Image.open(root / item["path"]).convert("RGB"))
            ok.append(item)
        except Exception as e:
            warnings.warn(f"Greska pri ucitavanju slike: {item['path']}: {e}")

    return imgs, ok

#za slike koje smo prethodno ucitali vraca listu vektora, i listu recnika koje daju info o tim slikama
def embed_catalog(root: Path, items: list[dict], embedder: FashionEmbedder, batch_size: int) -> tuple[np.ndarray, list[dict]]:
    kept = []
    chunks = []

    for i in tqdm(range(0, len(items), batch_size), desc = "Indeksiranje kataloga"):
        imgs, ok = load_batch(root, items[i:i+batch_size])

        if imgs:
            chunks.append(embedder.embed_images(imgs, batch_size=len(imgs)))
            kept += ok

    if not chunks:
            raise SystemExit(f"Nijedna slika u '{root}' nije mogla da se ucita.")

    return np.concatenate(chunks).astype("float32"), kept

#ako za neku sliku fali kategorija onda ce FashionCLIP da radi zero-shot da je odredi
def fill_categories(items: list[dict], image_embeddings: np.ndarray, embedder: FashionEmbedder):
    missing_category = []

    for i, item in enumerate(items):
        if not item["category"]:
            missing_category.append(i)

    if missing_category:
        text_embeddings = embedder.embed_texts([GROUP_PROMPTS[i] for i in GROUPS])
        predictions = (image_embeddings[missing_category] @ text_embeddings.T).argmax(axis=1)
        for i, p in zip(missing_category, predictions):
            items[i]["category"] = GROUPS[int(p)]

    for it in items:
        it["group"] = to_group(it["category"])

#napravi se faiss indeks za brzo pretrazivanje vektora iz kataloga, meta cuva podatke o slikama
def save_index(out_dir: str, root: Path, image_embeddings: np.ndarray, items: list[dict]):
    index = faiss.IndexFlatIP(image_embeddings.shape[1])
    index.add(image_embeddings)

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "catalog.faiss").write_bytes(faiss.serialize_index(index).tobytes())
    (out / "meta.json").write_text(
        json.dumps({"root":str(root), "items":items}, ensure_ascii=False, indent=1),
        encoding="utf-8")

def build_catalog_index(catalog_dir: str, out_dir: str, embedder: FashionEmbedder, metadata: str | None = None, batch_size: int = 32) -> int:
    root = Path(catalog_dir).resolve()
    items = collect_catalog(root, metadata)
    if not items:
        raise SystemExit(f"Nema slika u '{root}'.")

    image_embeddings, kept = embed_catalog(root, items, embedder, batch_size)
    fill_categories(kept, image_embeddings, embedder)
    save_index(out_dir, root, image_embeddings, kept)

    return len(kept)

class CatalogIndex:
    def __init__(self, index_dir, catalog_root=None):
        d = Path(index_dir)
        if not (d / "catalog.faiss").exists():
            raise FileNotFoundError(f"Indeks nije pronadjen u '{d}'. Prvo pokrenite: python main.py index")

        self.index = faiss.deserialize_index(np.frombuffer((d / "catalog.faiss").read_bytes(), dtype=np.uint8))
        meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))

        self.root = Path(meta["root"])
        if not self.root.exists() and catalog_root:
            self.root = Path(catalog_root)

        self.items = meta["items"]

    def __len__(self) -> int:
        return self.index.ntotal

    #trazimo k slika sa najvise poklapanja sa nasom slikom ciji je vector vec
    #dodala sam i min score ako je poklapanje bas lose da ne udje u k rezultata, vratice se manje od k
    def search(self, vec: np.ndarray, k: int = 5, group: str | None = None, min_score: float = 0.0) -> list[dict]:
        n = self.index.ntotal
        q = vec.reshape(1, -1).astype("float32")

        fetch = min(n, max(k * 30, 200)) if group else min(n, k)

        while True:
            scores, ids = self.index.search(q, fetch) #sortira po score
            hits = []
            for s, i in zip(scores[0], ids[0]):
                if i < 0: #faiss vraca -1 na ona mesta gde nema rezultata
                    continue

                if s < min_score:
                    return hits

                it = self.items[i]
                if group and it["group"] != group:
                    continue

                hits.append({
                    "score": float(s),
                    "category": it["category"],
                    "group": it["group"],
                    "rel_path": it["path"],
                    "path": str(self.root / it["path"])})

                if len(hits) == k:
                    return hits

            if fetch >= n:
                return hits

            fetch = n







