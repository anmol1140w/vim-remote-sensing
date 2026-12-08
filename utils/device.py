import torch


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve compute device cleanly across CUDA, Intel XPU, Apple MPS, and CPU."""
    req = (requested or "auto").lower()
    if req == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if hasattr(torch, "xpu") and torch.xpu.is_available():
            return torch.device("xpu")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if req == "cuda" and not torch.cuda.is_available():
        return resolve_device("auto")
    if req == "xpu" and not (hasattr(torch, "xpu") and torch.xpu.is_available()):
        return resolve_device("auto")
    return torch.device(req)
