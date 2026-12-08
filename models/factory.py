from .vim_mae import MaskedAutoencoderVim
from .classifier import VimClassifier


def build_vim_mae_from_config(config: dict) -> MaskedAutoencoderVim:
    """Instantiate MaskedAutoencoderVim from a parsed YAML config dict."""
    ds_cfg = config["dataset"]
    m_cfg = config["model"]
    return MaskedAutoencoderVim(
        img_size=ds_cfg["image_size"],
        patch_size=m_cfg["patch_size"],
        in_chans=m_cfg["in_chans"],
        embed_dim=m_cfg["embed_dim"],
        depth=m_cfg["depth"],
        decoder_embed_dim=m_cfg["decoder_embed_dim"],
        decoder_depth=m_cfg["decoder_depth"],
        d_state=m_cfg.get("d_state", 16),
        d_conv=m_cfg.get("d_conv", 4),
        expand=m_cfg.get("expand", 2),
        scan_mode=m_cfg.get("scan_mode", "cross_scan"),
        rms_norm=m_cfg.get("rms_norm", True),
        drop_path_rate=m_cfg.get("drop_path", 0.0),
    )


def build_classifier_from_config(
    config: dict, freeze_encoder: bool = False
) -> VimClassifier:
    """Instantiate VimClassifier backed by a fresh MaskedAutoencoderVim encoder."""
    mae = build_vim_mae_from_config(config)
    return VimClassifier(
        encoder=mae.encoder,
        num_classes=config["dataset"]["num_classes"],
        pool_mode=config["model"].get("pool_mode", "mean"),
        freeze_encoder=freeze_encoder,
    )
