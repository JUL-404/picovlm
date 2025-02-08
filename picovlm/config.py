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


PRESET_CONFIGS = {
    "pico-siglip-tinyllama": PicoVLMConfig(
        vision_model_name="google/siglip-base-patch16-224",
        llm_model_name="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        vision_hidden_size=768,
        hidden_size=2048,
    ),
    "pico-siglip-phi2": PicoVLMConfig(
        vision_model_name="google/siglip-base-patch16-384",
        llm_model_name="microsoft/phi-2",
        image_size=384,
        vision_hidden_size=768,
        hidden_size=2560,
    ),
    "nano-siglip-qwen2-0.5b": PicoVLMConfig(
        vision_model_name="google/siglip-base-patch16-224",
        llm_model_name="Qwen/Qwen2-0.5B",
        vision_hidden_size=768,
        hidden_size=896,
    ),
}


def get_preset(name: str) -> PicoVLMConfig:
    if name not in PRESET_CONFIGS:
        raise KeyError(f"unknown preset '{name}'. available: {list(PRESET_CONFIGS)}")
    return PRESET_CONFIGS[name]
