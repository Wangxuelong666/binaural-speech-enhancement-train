from .baselines import BCCTN, BiTasNet, DBSEnh, LBCCN
from .gtcrn_half_binaural import GTCRN_Half_Binaural
from .gtcrn_half_binaural_v3 import GTCRN_Half_Binaural_V3

MODEL_REGISTRY = {
    "GTCRN_Half_Binaural": GTCRN_Half_Binaural,
    "GTCRN_Half_Binaural_V3": GTCRN_Half_Binaural_V3,
    "BCCTN": BCCTN,
    "LBCCN": LBCCN,
    "BiTasNet": BiTasNet,
    "DBSEnh": DBSEnh,
}


def build_model(name: str = "GTCRN_Half_Binaural", **kwargs):
    if name not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{name}', available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[name](**kwargs)


__all__ = [
    "GTCRN_Half_Binaural",
    "GTCRN_Half_Binaural_V3",
    "BCCTN",
    "LBCCN",
    "BiTasNet",
    "DBSEnh",
    "build_model",
]
