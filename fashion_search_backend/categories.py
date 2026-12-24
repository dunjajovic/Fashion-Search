"""Mapiranje razlicitih naziva klasa (Fashionpedia, DeepFashion2, folderi kataloga)
na nekoliko grubih grupa. Pretraga se filtrira po grupi, pa jakna iz fotografije
ne dobija kao rezultat farmerke samo zato sto su slicne boje."""
from __future__ import annotations

GROUPS = ["top", "outerwear", "bottom", "dress", "shoes", "bag", "headwear", "accessory"]

_KEYWORDS: list[tuple[str, list[str]]] = [
    ("dress", ["dress", "jumpsuit"]),
    ("outerwear", ["jacket", "coat", "cardigan", "vest", "cape", "outwear", "blazer", "parka"]),
    ("bottom", ["pants", "shorts", "skirt", "trousers", "tights", "stockings", "leg warmer", "jeans", "leggings"]),
    ("top", ["shirt", "blouse", "top", "sweater", "sweatshirt", "hoodie", "sling", "polo", "tunic"]),
    ("shoes", ["shoe", "sock", "boot", "sneaker", "sandal", "heel"]),
    ("bag", ["bag", "wallet", "backpack", "purse"]),
    ("headwear", ["hat", "headband", "cap", "beanie"]),
]

#kada slika u katalogu nema kategoriju FashionCLIP ce koristiti ovaj opis da uporedi sliku
GROUP_PROMPTS = {
    "top": "a photo of a shirt, blouse, t-shirt or sweater",
    "outerwear": "a photo of a jacket, coat, cardigan or vest",
    "bottom": "a photo of pants, jeans, shorts or a skirt",
    "dress": "a photo of a dress or jumpsuit",
    "shoes": "a photo of shoes, boots or sneakers",
    "bag": "a photo of a handbag, backpack or wallet",
    "headwear": "a photo of a hat, cap or headband",
    "accessory": "a photo of a fashion accessory such as a scarf, belt, glasses, tie or watch",
}

def to_group(name: str) -> str:
    n = name.lower().replace("_", " ").replace("-", " ")
    for group, words in _KEYWORDS:
        if any(w in n for w in words):
            return group
    return "accessory"
