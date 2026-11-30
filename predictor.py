"""
WildTrack AI — prediction engine.

Loads the two models trained in Colab (species + track group) and runs the
two-level prediction:   1) which KIND of track (18 groups, reliable)
                        2) which exact SPECIES (84 classes, best-guess)

Keeping this separate from the UI (app.py) is deliberate: the UI shows
things, this file decides things. Easier to test, easier to learn from.
"""
import os
from pathlib import Path
import json

import numpy as np
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms

APP_DIR = Path(__file__).parent
ART_DIR = APP_DIR / "artifacts"

# Confidence thresholds (probabilities). Tuned to be honest, not impressive.
HIGH_CONF = 0.65
MED_CONF = 0.40

# Basic upload sanity limits
MIN_SIDE_PX = 64
MAX_PIXELS = 50_000_000  # ~50MP, guards against decompression bombs


class InvalidImage(Exception):
    """Raised when an upload cannot be used; .reason is user-friendly."""
    def __init__(self, reason):
        super().__init__(reason)
        self.reason = reason


def artifacts_present() -> bool:
    return (ART_DIR / "species_model.pt").exists() and (ART_DIR / "group_model.pt").exists()


# --- cloud deployment support -------------------------------------------
# On Streamlit Cloud the trained models are not in the repo (too big for
# GitHub). Instead we fetch them once from the owner's Hugging Face repo.
HF_REPO = "drishti1976/wildtrack-results"
HF_FILE = "wildtrack_results.zip"


def _hf_token():
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        try:  # Streamlit secrets, when running under Streamlit
            import streamlit as st
            tok = st.secrets.get("HF_TOKEN")
        except Exception:
            tok = None
    return tok


def ensure_artifacts() -> bool:
    """Download + unpack the trained models if they are not present.
    Returns True when the artifacts are ready."""
    if artifacts_present():
        return True
    import zipfile
    from huggingface_hub import hf_hub_download
    ART_DIR.mkdir(parents=True, exist_ok=True)
    zpath = hf_hub_download(HF_REPO, HF_FILE, token=_hf_token())
    with zipfile.ZipFile(zpath) as z:
        z.extractall(ART_DIR)
    return artifacts_present()


def _load_model(path):
    import timm  # imported here so the app can start without timm in demo mode
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    model = timm.create_model(ckpt["backbone"], pretrained=False,
                              num_classes=len(ckpt["classes"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt


class WildTrackPredictor:
    """Loads once, predicts many times (app.py caches one instance)."""

    def __init__(self):
        self.species_model, sp = _load_model(ART_DIR / "species_model.pt")
        self.group_model, gr = _load_model(ART_DIR / "group_model.pt")
        self.species_classes = sp["classes"]
        self.group_classes = gr["classes"]
        self.img_size = sp["img_size"]
        maps = json.load(open(ART_DIR / "label_maps.json"))
        self.species_to_group = maps["species_to_group"]
        self.tf = transforms.Compose([
            transforms.Resize(int(self.img_size * 1.12)),
            transforms.CenterCrop(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])

    # ---------- input validation ----------
    @staticmethod
    def open_image(file) -> Image.Image:
        try:
            img = Image.open(file)
            img.load()
        except (UnidentifiedImageError, OSError, ValueError):
            raise InvalidImage("This file is not a readable image. "
                              "Please upload a JPG, PNG or WebP photo.")
        if img.width * img.height > MAX_PIXELS:
            raise InvalidImage("This image is extremely large. "
                              "Please upload a photo under 50 megapixels.")
        if min(img.size) < MIN_SIDE_PX:
            raise InvalidImage(f"This image is too small ({img.width}x{img.height}px). "
                              "The footprint detail is lost below 64px — please use a larger photo.")
        return img.convert("RGB")

    # ---------- inference ----------
    @torch.no_grad()
    def _tta_probs(self, model, x):
        # Same 4-view test-time augmentation the models were evaluated with
        views = [x, torch.flip(x, [3]), torch.flip(x, [2, 3]),
                 torch.flip(torch.flip(x, [3]), [2, 3])]
        return torch.stack([model(v).softmax(1)[0] for v in views]).mean(0).numpy()

    def predict(self, img: Image.Image) -> dict:
        x = self.tf(img).unsqueeze(0)
        p_species = self._tta_probs(self.species_model, x)
        p_group = self._tta_probs(self.group_model, x)

        top_sp = np.argsort(p_species)[::-1][:3]
        top_gr = np.argsort(p_group)[::-1][:3]

        species_top3 = [{"name": self.species_classes[i],
                         "prob": float(p_species[i]),
                         "group": self.species_to_group[self.species_classes[i]]}
                        for i in top_sp]
        group_top3 = [{"name": self.group_classes[i], "prob": float(p_group[i])}
                      for i in top_gr]

        g_conf, s_conf = group_top3[0]["prob"], species_top3[0]["prob"]
        consistent = species_top3[0]["group"] == group_top3[0]["name"]

        # Honest verdict logic: never claim more certainty than the model has.
        if g_conf >= HIGH_CONF and s_conf >= HIGH_CONF and consistent:
            verdict, level = "confident", "high"
        elif g_conf >= HIGH_CONF:
            verdict, level = "group_confident", "medium"
        elif g_conf >= MED_CONF:
            verdict, level = "tentative", "low"
        else:
            verdict, level = "uncertain", "none"

        return {"species_top3": species_top3, "group_top3": group_top3,
                "group_conf": g_conf, "species_conf": s_conf,
                "consistent": consistent, "verdict": verdict, "level": level}
