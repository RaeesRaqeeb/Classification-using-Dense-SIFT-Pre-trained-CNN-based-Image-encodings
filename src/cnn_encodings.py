from typing import List, Optional
import numpy as np
import torch
import timm
from PIL import Image
from timm.data import create_transform, resolve_data_config

# 5 pre-trained models on Hugging Face (`hf-hub:`) whose names contain "1K" or "21K"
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