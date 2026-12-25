"""FashionCLIP: pretvara slike (i tekst) u vektore karakteristika."""
from __future__ import annotations

import numpy as np
from PIL import Image

from .utils import pick_device

MODEL_ID = "patrickjohncyh/fashion-clip"

#model vraca objekat a nama treba samo tenzor koji je embedding koji predstavlja sliku ili tekst
#mada FashionCLIP vraca uvek tenzor
def _as_tensor(out):
    import torch

    if torch.is_tensor(out):
        return out

    for attr in ("pooler_output", "image_embeds", "text_embeds"):
        if getattr(out, attr, None) is not None:
            return getattr(out, attr)


    return out[0]


class FashionEmbedder:
    #procesor priprema podatke o slici za prosledjivanje modelu koji treba da ih obradi
    def __init__(self, device: str | None = None, model_id: str = MODEL_ID):
        from transformers import CLIPModel, CLIPProcessor

        self.device = pick_device(device)
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)

    #racunamo embeddinge za slike, prvo pripremimo podatke pa prosledimo modelu da dobijemo vektore koje
    #i normalizujemo da bismo lakse kasnije uporedjivali slicne komade
    #bolje u batchevima zbog memorije ako ima mnogo slika ali nece vrv
    def embed_images(self, images: list[Image.Image], batch_size: int = 32) -> np.ndarray:
        import torch

        embeddings = []

        for i in range(0, len(images), batch_size):
            batch = images[i:i + batch_size]
            prepared_images = self.processor(images=batch, return_tensors="pt").to(self.device)

            with torch.no_grad():
                image_vectors = _as_tensor(self.model.get_image_features(**prepared_images))

            image_vectors = torch.nn.functional.normalize(image_vectors, dim=-1)

            embeddings.append(image_vectors.cpu().numpy().astype("float32"))

        return np.concatenate(embeddings) if embeddings else np.zeros((0, 512), dtype="float32")

    #isto kao za slike, ove normalizovane vektore za tekst uporedjuem sa vektorima slika
    def embed_texts(self, texts: list[str]) -> np.ndarray:
        import torch

        prepared_texts = self.processor(text=texts, return_tensors="pt", padding=True).to(self.device)

        with torch.no_grad():
            text_vectors = _as_tensor(self.model.get_text_features(**prepared_texts))

        text_vectors = torch.nn.functional.normalize(text_vectors, dim=-1)

        return text_vectors.cpu().numpy().astype("float32")
