from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PicoVLMConfig:
    # vision
    vision_model_name: str = "google/siglip-base-patch16-224"
    image_size: int = 224
    patch_size: int = 16
    vision_hidden_size: int = 768

    # language
    llm_model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    hidden_size: int = 2048
    max_seq_len: int = 2048

    # projector
    projector_type: str = "mlp2x_gelu"

    # image token handling
    image_token: str = "<image>"
    image_token_id: Optional[int] = None

    # misc
    dtype: str = "bfloat16"
