import torch
from .utils import state_scale


def apply_attack(update, attack: str, strength: float = 5.0):
    """Apply a Byzantine update attack.

    sign_flip is norm-preserving: Delta -> -Delta.
    scaled_sign_flip is the stronger amplified variant: Delta -> -strength*Delta.
    Keeping these separate avoids accidentally turning an ordinary sign-flip
    experiment into a model-replacement-strength attack.
    """
    attack = attack.lower()
    if attack == "none":
        return update
    if attack == "sign_flip":
        return {k: -v for k, v in update.items()}
    if attack == "scaled_sign_flip":
        return {k: -strength * v for k, v in update.items()}
    if attack == "gaussian":
        out = {}
        for k, v in update.items():
            std = v.detach().float().std().item()
            sigma = strength * max(std, 1e-4)
            out[k] = torch.randn_like(v) * sigma
        return out
    if attack == "model_replacement":
        return state_scale(update, strength)
    raise ValueError(f"Unknown attack: {attack}")
