import math


def adjust_learning_rate(optimizer, epoch: float, config: dict) -> float:
    """Half-cycle cosine learning rate decay after linear warmup."""
    warmup_epochs = max(1, config["warmup_epochs"])
    total_epochs = max(warmup_epochs + 1, config["epochs"])

    if epoch < warmup_epochs:
        lr = config["base_lr"] * epoch / warmup_epochs
    else:
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        lr = config["min_lr"] + (config["base_lr"] - config["min_lr"]) * 0.5 * (
            1.0 + math.cos(math.pi * progress)
        )

    for param_group in optimizer.param_groups:
        lr_scale = param_group.get("lr_scale", 1.0)
        param_group["lr"] = lr * lr_scale
    return lr
