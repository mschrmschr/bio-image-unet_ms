"""Losses of bio_image_unet.unet and their use through Trainer(loss_function=..., loss_kwargs=...)."""
import numpy as np
import pytest
import tifffile
import torch
import torch.nn.functional as F

from bio_image_unet.unet import DataProcess, Trainer, Unet
from bio_image_unet.unet.losses import (BCE_TverskyLoss, BCEDiceLoss, ClampedFocalTverskyLoss, FocalTverskyLoss,
                                        SoftDiceLoss, TverskyLoss, svls_soften)
from bio_image_unet.unet.train import LOSSES


def _pair(seed=0, shape=(2, 1, 16, 16)):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(shape, generator=g), (torch.rand(shape, generator=g) > 0.6).float()


def test_dice_default_is_the_original_formula():
    logits, targets = _pair()
    p = torch.sigmoid(logits).view(2, -1)
    t = targets.view(2, -1)
    expected = 1 - (2 * ((p * t).sum(1) + 1.0) / (p.sum(1) + t.sum(1) + 1.0)).mean()
    assert torch.allclose(SoftDiceLoss()(logits, targets), expected)


def test_corrected_dice_is_zero_for_perfect_predictions():
    empty_logits, empty = torch.full((1, 1, 8, 8), -50.0), torch.zeros(1, 1, 8, 8)
    full_logits, full = torch.full((1, 1, 8, 8), 50.0), torch.ones(1, 1, 8, 8)
    assert SoftDiceLoss()(empty_logits, empty).item() == pytest.approx(-1.0, abs=1e-5)  # the original's flaw
    assert SoftDiceLoss(corrected_smooth=True)(empty_logits, empty).item() == pytest.approx(0.0, abs=1e-5)
    assert SoftDiceLoss(corrected_smooth=True)(full_logits, full).item() == pytest.approx(0.0, abs=1e-5)
    assert BCEDiceLoss(0.0, 1.0, corrected_smooth=True)(full_logits, full).item() == pytest.approx(0.0, abs=1e-5)


def test_focal_tversky_with_gamma_one_is_tversky():
    logits, targets = _pair(1)
    plain = TverskyLoss(0.3, 0.7, smooth=1e-6)(logits, targets)
    assert torch.allclose(FocalTverskyLoss(0.3, 0.7, gamma=1.0)(logits, targets), plain)


def test_focal_tversky_gradient_is_finite_at_a_perfect_prediction():
    logits = torch.full((1, 1, 8, 8), 30.0, requires_grad=True)
    FocalTverskyLoss(gamma=4 / 3)(logits, torch.ones(1, 1, 8, 8)).backward()
    assert torch.isfinite(logits.grad).all()


def test_clamped_focal_tversky_has_no_gradient_above_the_cap():
    logits = torch.full((1, 1, 8, 8), 30.0, requires_grad=True)
    ClampedFocalTverskyLoss(ti_ceiling_eps=1e-3)(logits, torch.ones(1, 1, 8, 8)).backward()
    assert torch.count_nonzero(logits.grad) == 0


def test_bce_tversky_terms():
    logits, targets = _pair(2)
    bce_only = BCE_TverskyLoss(bce_weight=1.0, tversky_weight=0.0)(logits, targets)
    assert torch.allclose(bce_only, F.binary_cross_entropy_with_logits(logits, targets))
    tv_only = BCE_TverskyLoss(0.3, 0.7, bce_weight=0.0, tversky_weight=1.0)(logits, targets)
    assert torch.allclose(tv_only, TverskyLoss(0.3, 0.7, smooth=1e-6)(logits, targets))
    weighted = BCE_TverskyLoss(bce_weight=1.0, tversky_weight=0.0, pos_weight=5.0)(logits, targets)
    assert weighted > bce_only


def test_svls_softens_borders_only():
    t = torch.zeros(1, 1, 32, 32)
    t[..., 8:24, 8:24] = 1
    soft = svls_soften(t, 1.0)
    assert soft[0, 0, 16, 16] == pytest.approx(1.0, abs=1e-6)   # object interior
    assert soft[0, 0, 0, 0] == pytest.approx(0.0, abs=1e-6)     # background far from the object
    assert 0.0 < soft[0, 0, 8, 16] < 1.0                         # border
    assert torch.equal(svls_soften(t[:, 0], 1.0), soft[:, 0])    # (B, H, W) as the Trainer passes it
    assert svls_soften(t, 0.0) is t


def _dataset(tmp_path):
    rng = np.random.RandomState(0)
    img_dir, mask_dir = tmp_path / 'img', tmp_path / 'mask'
    img_dir.mkdir()
    mask_dir.mkdir()
    for i in range(2):
        tifffile.imwrite(img_dir / f'{i}.tif', (rng.rand(32, 32) * 255).astype('uint8'))
        tifffile.imwrite(mask_dir / f'{i}.tif', ((rng.rand(32, 32) > 0.5) * 255).astype('uint8'))
    return DataProcess((str(img_dir) + '/', str(mask_dir) + '/'), dim_out=(32, 32), aug_factor=2,
                       data_path=str(tmp_path / 'data'))


@pytest.mark.parametrize('name, kwargs', [
    ('BCEDice', {'corrected_smooth': True}), ('Tversky', {}), ('logcoshTversky', {}),
    ('FocalTversky', {'gamma': 2.0}), ('ClampedFocalTversky', {}),
    ('BCE_Tversky', {'pos_weight': 5.0, 'svls_sigma': 1.0, 'bce_focal_gamma': 2.0})])
def test_trainer_trains_with_every_loss(tmp_path, name, kwargs):
    assert name in LOSSES
    trainer = Trainer(_dataset(tmp_path), num_epochs=1, network=Unet, batch_size=1, n_filter=4, device='cpu',
                      save_dir=str(tmp_path / 'save'), loss_function=name, loss_kwargs=kwargs, val_split=0.5)
    trainer._Trainer__iterate(0, 'train')
    assert np.isfinite(float(trainer._Trainer__iterate(0, 'val')))
    assert trainer.params['loss_kwargs'] == kwargs
