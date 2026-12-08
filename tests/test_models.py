import pytest
import torch

from losses.reconstruction_loss import MAELoss
from models import (
    BidirectionalMamba,
    MaskedAutoencoderVim,
    VimClassifier,
    random_masking_spatial,
)


def test_spatial_masking_preserves_order_and_inverses():
    torch.manual_seed(0)
    x = torch.arange(16, dtype=torch.float32).view(1, 16, 1).repeat(2, 1, 8)
    x_masked, mask, ids_restore, row_2_col, col_2_row = random_masking_spatial(
        x, mask_ratio=0.75
    )

    assert x_masked.shape == (2, 4, 8)
    assert mask.shape == (2, 16)
    assert ids_restore.shape == (2, 16)
    assert torch.all(mask.sum(dim=1) == 12)

    # Kept patch values must appear in strictly increasing row-major order.
    kept_indices = x_masked[:, :, 0]
    assert torch.all(kept_indices[:, 1:] > kept_indices[:, :-1])

    # row_2_col and col_2_row must be exact inverses.
    x_col = torch.gather(x_masked, dim=1, index=row_2_col.unsqueeze(-1).expand(-1, -1, 8))
    x_restored_row = torch.gather(
        x_col, dim=1, index=col_2_row.unsqueeze(-1).expand(-1, -1, 8)
    )
    assert torch.allclose(x_masked, x_restored_row)


def test_bidirectional_mamba_forward_and_backward():
    mixer = BidirectionalMamba(d_model=32, d_state=8, d_conv=4, expand=2)
    x = torch.randn(2, 16, 32, requires_grad=True)
    y = mixer(x)
    assert y.shape == x.shape
    loss = y.pow(2).mean()
    loss.backward()
    assert x.grad is not None
    assert torch.isfinite(x.grad).all()


@pytest.mark.parametrize("scan_mode", ["bidirectional", "cross_scan"])
def test_vim_mae_and_classifier_shapes(scan_mode):
    model = MaskedAutoencoderVim(
        img_size=32,
        patch_size=4,
        in_chans=3,
        embed_dim=32,
        depth=2,
        decoder_embed_dim=16,
        decoder_depth=1,
        d_state=8,
        scan_mode=scan_mode,
    )
    imgs = torch.randn(2, 3, 32, 32)
    pred, mask = model(imgs, mask_ratio=0.75)

    assert pred.shape == (2, 64, 48)
    assert mask.shape == (2, 64)

    criterion = MAELoss(norm_pix_loss=True)
    loss = criterion(imgs, pred, mask, patch_size=4)
    assert torch.isfinite(loss)
    loss.backward()

    classifier = VimClassifier(model.encoder, num_classes=10, pool_mode="mean")
    logits = classifier(imgs)
    assert logits.shape == (2, 10)
    feats = classifier.forward_features(imgs)
    assert feats.shape == (2, 32)


def test_vim_classifier_freeze_encoder():
    model = MaskedAutoencoderVim(
        img_size=32,
        patch_size=4,
        embed_dim=32,
        depth=1,
        decoder_embed_dim=16,
        decoder_depth=1,
        d_state=8,
    )
    classifier = VimClassifier(model.encoder, num_classes=10, freeze_encoder=True)
    assert all(not p.requires_grad for p in classifier.encoder.parameters())
    assert all(p.requires_grad for p in classifier.head.parameters())


def test_find_eurosat_rgb_root_prefers_rgb_over_allbands(tmp_path):
    from datasets.download_eurosat import EUROSAT_CLASSES, find_eurosat_rgb_root

    allbands = tmp_path / "EuroSATallBands"
    rgb = tmp_path / "EuroSAT"
    for cls in EUROSAT_CLASSES:
        (allbands / cls).mkdir(parents=True)
        (rgb / cls).mkdir(parents=True)
    (allbands / "AnnualCrop" / "sample.tif").write_bytes(b"tif")
    (rgb / "AnnualCrop" / "sample.jpg").write_bytes(b"jpg")

    assert find_eurosat_rgb_root(str(tmp_path)) == str(rgb)
