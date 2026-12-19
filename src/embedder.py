from __future__ import annotations

from pathlib import Path
import numpy as np
import open_clip
from PIL import Image
from pillow_heif import register_heif_opener
import torch

register_heif_opener()

MODEL_NAME = "ViT-B-32"
PRETRAINED = "laion2b_s34b_b79k"
MODEL_ID = f"{MODEL_NAME}:{PRETRAINED}"


class ClipEmbedder:
    def __init__(self, model_name: str = MODEL_NAME, pretrained: str = PRETRAINED) -> None:
        self.device = "mps" if torch.backends.mps.is_available() else "cpu"
        self.model_id = f"{model_name}:{pretrained}"
        self.model, _, self.preprocess = open_clip.create_model_and_transforms(
            model_name, pretrained=pretrained, device=self.device
        )
        self.model.eval()
        self.tokenizer = open_clip.get_tokenizer(model_name)

    @torch.no_grad()
    def embed_image(self, image_path: str | Path) -> np.ndarray:
        with Image.open(image_path) as img:
            rgb = img.convert("RGB")
            tensor = self.preprocess(rgb).unsqueeze(0).to(self.device)
        features = self.model.encode_image(tensor)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze(0).cpu().numpy().astype(np.float32)

    @torch.no_grad()
    def embed_text(self, text: str) -> np.ndarray:
        tokens = self.tokenizer([text]).to(self.device)
        features = self.model.encode_text(tokens)
        features = features / features.norm(dim=-1, keepdim=True)
        return features.squeeze(0).cpu().numpy().astype(np.float32)
