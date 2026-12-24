"""Sva podesavanja na jednom mestu. Podrazumevane vrednosti rade bez ikakve konfiguracije;
bilo koja se moze promeniti promenljivom okruzenja FASHION_<IME>, npr. FASHION_WEB_GL=de."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]   #koren projekta (putanje ne zavise od foldera iz kog se pokrece)
CATALOG_URL_PREFIX = "/catalog"              #odakle server servira slike kataloga

#pomocne funkcije

#za citanje environment promenljivih koje su potrebne (svaka pocinje sa FASHION_nesto)
#cast je tip u kom zelimo da vratimo vrednost prom okruzenja npr bool, int, str ako nije navedeno
def _env(name: str, default, cast=str):
    v = os.environ.get(f"FASHION_{name}")
    if v is None or v.strip() == "":
        return default
    if cast is bool:
        return v.strip().lower() in ("1", "true", "yes", "on")
    return cast(v.strip())

#vraca putanje
def _path(name: str, default: Path) -> Path:
    p = Path(_env(name, default, Path))
    return p if p.is_absolute() else ROOT / p

#pravimo klasu da bi smo imali objekat koji grupise sva podesavanja aplikacije
@dataclass(frozen=True)
class Settings:
    #putanje do odg fajlova ili foldera
    yolo_weights: Path
    sam_weights: Path
    weights_dir: Path
    catalog_dir: Path
    index_dir: Path
    training_dir: Path
    cache_dir: Path
    frontend_dir: Path

    #model
    device: str | None
    segment: bool               #moze i bez segmentacije tj SAM 2
    detect_conf: float          #minimalna pouzdanost za YOLO da prihvati detekciju
    detect_iou: float           #kaze koliko se dva okvira preklapaju, potrebno kada se vise puta detektuje isti komad odece
    max_items: int              #maksimalni broj komada koji se prepoznaju na slici
    merge_gap: float            #kad su detekcije bliske jedna drugoj to je parametar za njihovo preklapanje
    max_image_side: int         #vece slike se smanjuju na ovu duzu stranu

    #rezultati
    top_k: int                  #koliko najslicnijih rezultata iz kataloga da se vrati za prikaz
    web_k: int                  #koliko linkova sa interneta za jedan komad
    web_candidates: int         #koliko proizvoda se uzme sa interneta pre nego sto se izaberu web_k
    web_gl: str                 #drzava za pretragu
    web_hl: str                 #jezik pretrage i rezultata

    #server
    max_upload_mb: int          #najveca slika u MB
    cors_origins: tuple[str, ...]  #koje web stranice smeju da salju zahteve serveru

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def load_settings() -> Settings:
    weights = _path("WEIGHTS_DIR", ROOT / "weights")
    return Settings(
        yolo_weights=_path("YOLO_WEIGHTS", weights / "clothing.pt"),
        sam_weights=_path("SAM_WEIGHTS", weights / "sam2.1_b.pt"),
        weights_dir=weights,
        catalog_dir=_path("CATALOG_DIR", ROOT / "data" / "catalog"),
        index_dir=_path("INDEX_DIR", ROOT / "data" / "index"),
        training_dir=_path("TRAINING_DIR", ROOT / "training-data"),
        cache_dir=_path("CACHE_DIR", ROOT / ".cache"),
        frontend_dir=_path("FRONTEND_DIR", ROOT / "frontend"),
        device=_env("DEVICE", None),
        segment=_env("SEGMENT", True, bool),
        detect_conf=_env("DETECT_CONF", 0.25, float),
        detect_iou=_env("DETECT_IOU", 0.6, float),
        max_items=_env("MAX_ITEMS", 10, int),
        merge_gap=_env("MERGE_GAP", 0.01, float),
        max_image_side=_env("MAX_IMAGE_SIDE", 1600, int),
        top_k=_env("TOP_K", 5, int),
        web_k=_env("WEB_K", 5, int),
        web_candidates=_env("WEB_CANDIDATES", 20, int),
        web_gl=_env("WEB_GL", "us"),
        web_hl=_env("WEB_HL", "en"),
        max_upload_mb=_env("MAX_UPLOAD_MB", 10, int),
        cors_origins=tuple(o.strip() for o in _env("CORS_ORIGINS", "*").split(",") if o.strip()),
    )

def load_api_key() -> str | None:
    """SerpApi kljuc: promenljiva SERPAPI_API_KEY, pa token.txt u korenu projekta
    (ili jedan folder iznad, kako je ranije bilo). token.txt je u .gitignore."""
    k = os.environ.get("SERPAPI_API_KEY", "").strip().strip("\"'")
    if k:
        return k
    for p in (ROOT / "token.txt", ROOT.parent / "token.txt"):
        if p.is_file():
            text = p.read_text(encoding="utf-8-sig").strip()
            if text:
                return text.splitlines()[0].strip().strip("\"'")
    return None
