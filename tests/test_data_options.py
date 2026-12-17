"""Opt-in options of unet.DataProcess (validation held out before augmentation, extra augmentations, CLAHE)
and their use by Trainer / Predict."""
import json
import os

import numpy as np
import pytest
import tifffile
import torch
from albumentations import Compose

from bio_image_unet.unet import DataProcess, Predict, Trainer, Unet
from bio_image_unet.unet.augmentations import (PoissonGaussianNoise, RandomAnisotropicBlur, RandomGammaRange,
                                               RandomIntensityRamp, apply_clahe_u8)


def _source(tmp_path, names, shape=(64, 64), seed=0):
    rng = np.random.RandomState(seed)
    img_dir, mask_dir = tmp_path / 'img', tmp_path / 'mask'
    img_dir.mkdir(exist_ok=True)
    mask_dir.mkdir(exist_ok=True)
    for name in names:
        tifffile.imwrite(img_dir / f'{name}.tif', (rng.rand(*shape) * 1000).astype('uint16'))
        tifffile.imwrite(mask_dir / f'{name}.tif', ((rng.rand(*shape) > 0.5) * 255).astype('uint8'))
    return str(img_dir) + '/', str(mask_dir) + '/'


def _build(tmp_path, names=('a', 'b', 'c', 'd', 'e'), sub='data', **kw):
    kw.setdefault('aug_factor', 2)
    return DataProcess(_source(tmp_path, names), dim_out=(32, 32), data_path=str(tmp_path / sub), **kw)


def _tiles_of(image, size=32):
    return [image[x:x + size, y:y + size] for x in (0, 32) for y in (0, 32)]


def test_default_has_no_held_out_tiles(tmp_path):
    data = _build(tmp_path)
    assert data.val_indices is None
    assert not os.path.exists(tmp_path / 'data' / 'val')
    assert not os.path.exists(tmp_path / 'data' / 'split_info.json')
    assert len(data) == 5 * 4 * 2


def test_whole_images_are_held_out_before_augmentation(tmp_path):
    data = _build(tmp_path, holdout_val=True, val_split=0.2, seed=1)
    with open(tmp_path / 'data' / 'split_info.json') as f:
        info = json.load(f)
    assert info['held_out'] == 'groups' and len(info['val_groups']) == 1 and info['n_val_tiles'] == 4
    assert len(data) == 4 * 4 * 2 + 4                 # augmented training tiles + 4 original validation tiles
    assert data.val_indices == list(range(32, 36))
    # the validation tiles are exactly the unaugmented tiles of the held-out image
    held = tifffile.imread(tmp_path / 'data' / 'image' / f"{info['val_groups'][0]}.tif")[0]
    expected = sorted(t.tobytes() for t in _tiles_of(held))
    got = sorted((data[i]['image'].numpy()[0] * 255).round().astype('uint8').tobytes() for i in data.val_indices)
    assert got == expected


def test_groups_stay_together(tmp_path):
    groups = {'a': 'G1', 'b': 'G1', 'c': 'G2', 'd': 'G2', 'e.tif': 'G3', 'f': 'G3'}
    _build(tmp_path, names=('a', 'b', 'c', 'd', 'e', 'f'), holdout_val=True, val_split=0.33, holdout_groups=groups)
    with open(tmp_path / 'data' / 'split_info.json') as f:
        info = json.load(f)
    assert info['held_out'] == 'groups' and len(info['val_groups']) == 1 and info['n_val_tiles'] == 8


def test_single_image_falls_back_to_single_tiles(tmp_path):
    data = _build(tmp_path, names=('only',), holdout_val=True, val_split=0.25)
    with open(tmp_path / 'data' / 'split_info.json') as f:
        assert json.load(f)['held_out'] == 'tiles'
    assert len(data.val_indices) == 1 and len(data) == 3 * 2 + 1


def test_reused_dataset_keeps_the_split(tmp_path):
    built = _build(tmp_path, holdout_val=True)
    reused = DataProcess((None, None), dim_out=(32, 32), aug_factor=2, data_path=str(tmp_path / 'data'),
                         create=False, holdout_val=True)
    assert reused.val_indices == built.val_indices and len(reused) == len(built)


def test_trainer_validates_on_the_held_out_tiles(tmp_path):
    data = _build(tmp_path, holdout_val=True)
    t = Trainer(data, num_epochs=1, network=Unet, batch_size=2, n_filter=4, device='cpu',
                save_dir=str(tmp_path / 'save'), val_split=0.9)  # val_split of the Trainer is not used
    assert list(t.val_loader.dataset.indices) == data.val_indices
    assert not set(t.train_loader.dataset.indices) & set(data.val_indices)
    t.start()
    assert torch.load(tmp_path / 'save' / 'model.pt', weights_only=False)['holdout_val'] is True


def _apply(transform, img, seed=0):
    return Compose([transform], p=1.0, seed=seed)(image=img)['image']


def test_gamma():
    img = np.tile(np.arange(0, 256, 16, dtype=np.uint8), (16, 1))[..., None]
    out = _apply(RandomGammaRange((2.0, 2.0), p=1.0), img)
    np.testing.assert_array_equal(out, np.clip(np.rint(255 * (img / 255.0) ** 2), 0, 255).astype(np.uint8))


def test_ramp():
    out = _apply(RandomIntensityRamp((0.5, 0.5), p=1.0), np.full((32, 32, 1), 200, np.uint8))
    assert out.max() == 200 and out.min() == 100


def test_anisotropic_blur():
    img = np.zeros((31, 31, 1), np.uint8)
    img[15, 15] = 255
    out = _apply(RandomAnisotropicBlur((2.0, 2.0), p=1.0), img)
    assert out.shape == img.shape and out[15, 15, 0] < 255 and out[15, 17, 0] > 0
    flat = np.full((16, 16, 1), 77, np.uint8)
    np.testing.assert_array_equal(_apply(RandomAnisotropicBlur((2.0, 2.0), p=1.0), flat), flat)


def test_poisson_noise_magnitude():
    img = np.full((128, 128, 1), 128, np.uint8)
    out = _apply(PoissonGaussianNoise((100.0, 100.0), p=1.0), img).astype(float)
    expected_sd = np.sqrt(100 * 128 / 255) / 100 * 255  # Poisson sd in photons, in grey values
    assert abs(out.mean() - 128) < 2 and abs(out.std() - expected_sd) < 0.1 * expected_sd


@pytest.mark.parametrize('transform', [RandomGammaRange(p=1.0), RandomIntensityRamp(p=1.0),
                                       RandomAnisotropicBlur(p=1.0), PoissonGaussianNoise(p=1.0)])
def test_transforms_are_reproducible_with_a_seed(transform):
    img = (np.random.RandomState(0).rand(32, 32, 1) * 255).astype(np.uint8)
    assert np.array_equal(_apply(transform, img, seed=5), _apply(transform, img, seed=5))


def test_dataset_with_every_augmentation_is_reproducible(tmp_path):
    kw = dict(aug_flip=True, aug_gamma_limit=(0.7, 1.5), aug_ramp_limit=(0, 0.5), aug_aniso_blur_sigma=(0.1, 2),
              aug_poisson_photons=(50, 500), aug_read_noise_sigma=2.0, seed=3)
    a, b = _build(tmp_path, sub='a', **kw), _build(tmp_path, sub='b', **kw)
    assert all(torch.equal(a[i]['image'], b[i]['image']) and torch.equal(a[i]['mask'], b[i]['mask'])
               for i in range(len(a)))


def test_tiles_cover_the_whole_image(tmp_path):
    data = DataProcess(_source(tmp_path, ['x'], shape=(50, 70)), dim_out=(32, 32), aug_factor=None,
                       data_path=str(tmp_path / 'data'))
    X, Y = data._tile_starts((50, 70))
    covered = np.zeros((50, 70), bool)
    for x in X:
        for y in Y:
            covered[x:x + 32, y:y + 32] = True
    assert covered.all()


def test_clahe_in_training_and_prediction(tmp_path):
    data = _build(tmp_path, use_clahe=True, clahe_kernel_size=16)
    plain = tifffile.imread(_source(tmp_path, ['a'])[0] + 'a.tif')  # same file the dataset was built from
    assert data.use_clahe
    t = Trainer(data, num_epochs=1, network=Unet, batch_size=2, n_filter=4, device='cpu',
                save_dir=str(tmp_path / 'save'))
    t.start()
    ckpt = str(tmp_path / 'save' / 'model.pt')
    assert torch.load(ckpt, weights_only=False)['preprocess']['use_clahe'] is True

    def predict(name, **kw):
        out = tmp_path / f'{name}.tif'
        Predict(plain.astype('float32'), str(out), ckpt, resize_dim=(32, 32), show_progress=False, device='cpu',
                **kw)
        return tifffile.imread(out)
    auto, explicit, off = predict('auto'), predict('explicit', clahe=(16, 0.03)), predict('off', clahe=None)
    assert np.array_equal(auto, explicit) and not np.array_equal(auto, off)


def test_apply_clahe_u8_keeps_shape_and_type():
    img = (np.random.RandomState(0).rand(40, 50) * 255).astype(np.uint8)
    out = apply_clahe_u8(img, 16, 0.03)
    assert out.shape == img.shape and out.dtype == np.uint8 and not np.array_equal(out, img)
