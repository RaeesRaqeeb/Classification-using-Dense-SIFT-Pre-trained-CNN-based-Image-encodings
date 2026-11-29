from typing import List, Optional
import numpy as np
import torch
import timm
from PIL import Image
from timm.data import create_transform, resolve_data_config

IMAGENET_1K_21K_MODELS: List[str] = [
    "hf-hub:timm/resnet50.a1_in1k",
    "hf-hub:timm/convnext_small.fb_in22k_ft_in1k",
    "hf-hub:timm/efficientnet_b0.ra_in1k",
    "hf-hub:timm/densenet121.ra_in1k",
    "hf-hub:timm/vit_base_patch16_224.augreg_in21k_ft_in1k",
]


def validate_1k_21k_model_names(model_names: List[str]) -> None:
    for name in model_names:
        upper = name.upper()
        if "1K" not in upper and "21K" not in upper:
            raise ValueError(
                f"Model '{name}' must contain '1K' or '21K' (ImageNet-1K / ImageNet-21K)."
            )


class PretrainedCNNEncoder:
    def __init__(
        self,
        model_name: str,
        device: Optional[str] = None,
        batch_size: int = 32,
    ) -> None:
        validate_1k_21k_model_names([model_name])
        self.model_name = model_name
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.batch_size = batch_size

        # num_classes=0 strips the classification head and outputs pooled feature embeddings
        self.model = timm.create_model(model_name, pretrained=True, num_classes=0)
        self.model.to(self.device)
        self.model.eval()

        data_cfg = resolve_data_config({}, model=self.model)
        self.transform = create_transform(**data_cfg, is_training=False)

    @torch.inference_mode()
    def encode(self, image_paths: List[str]) -> np.ndarray:
        embeddings: List[np.ndarray] = []

        for start in range(0, len(image_paths), self.batch_size):
            batch_paths = image_paths[start : start + self.batch_size]
            tensors = []
            for p in batch_paths:
                with Image.open(p) as img:
                    tensors.append(self.transform(img.convert("RGB")))

            batch_tensor = torch.stack(tensors).to(self.device)
            feats = self.model(batch_tensor).cpu().numpy().astype(np.float32)

            norms = np.linalg.norm(feats, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1.0, norms)
            feats = feats / norms
            embeddings.append(feats)

        return np.vstack(embeddings)