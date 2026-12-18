# Bio Image U-Net (fork with training fixes and options)

Implementations of U-Net, Siam U-Net and 3D U-Net for biological image segmentation.

> **This is a fork.** It is adapted from the original
> [bio-image-unet](https://github.com/danihae/bio-image-unet) by Daniel Härtter and Yuxi Long. All credit for the
> package design and the network implementations goes to the original authors; the original MIT licence and
> copyright notice are kept in [LICENSE](LICENSE). This fork is not maintained by or affiliated with the original
> authors; please report problems with the changes below here, not upstream.
>
> **What differs from the original:** bug fixes in the 2D U-Net training (some of them change training results)
> and optional, off-by-default training features, plus a PyTorch compatibility fix for out-of-memory handling in
> the multi-output U-Nets. Everything is listed in [CHANGELOG.md](CHANGELOG.md). The Siam U-Net and 3D U-Net code is
> unchanged.
>
> If you use this code, please cite the original bio-image-unet repository and its authors.

## Installation
### This fork
``pip install git+https://github.com/mschrmschr/bio-image-unet_ms``

The package and import name stay `bio-image-unet` / `bio_image_unet`, so this fork replaces an installed original
version in the same environment.
### Original package
``pip install bio-image-unet`` (PyPI) or ``pip install git+https://github.com/danihae/bio-image-unet`` installs the
original without the changes of this fork.

## Usage example
Import package with ``import bio_image_unet``

Getting-started notebooks, unchanged from the original repository:
[U-Net](using_unet.ipynb) \
[Siam U-Net](using_siam_unet.ipynb)

## Optional training features (2D U-Net, `bio_image_unet.unet`)
All are off by default. Full reference with examples: [docs/training_options.md](docs/training_options.md);
what changed, including bug fixes that change training results: [CHANGELOG.md](CHANGELOG.md).

```python
from bio_image_unet.unet import DataProcess, Trainer, Predict

data = DataProcess(('images/', 'labels/'), dim_out=(256, 256), data_path='tiles/', seed=0,
                   holdout_val=True,                # validation = whole source images, held out before augmentation
                   aug_flip=True, aug_gamma_limit=(0.7, 1.5), aug_poisson_photons=(50, 500))
trainer = Trainer(data, num_epochs=100, save_dir='models/', save_name='model.pt', seed=0,
                  loss_function='BCE_Tversky', loss_params=(0.2, 0.8), loss_kwargs={'pos_weight': 10},
                  patience=10, mixed_precision=True, log=True)
trainer.start()
Predict('image.tif', 'result.tif', 'models/model.pt', network='auto')
```

- **Data**: validation held out by source image or group (`holdout_val`, `holdout_groups`), extra augmentations
  (`aug_flip`, `aug_gamma_limit`, `aug_ramp_limit`, `aug_aniso_blur_sigma`, `aug_poisson_photons`), CLAHE
  (`use_clahe`; recorded in the checkpoint and applied again by `Predict`), reproducible builds (`seed`).
- **Losses**: `FocalTversky`, `ClampedFocalTversky`, `BCE_Tversky` (with `pos_weight`, label smoothing, spatially
  varying label smoothing), `BCEDice` with `corrected_smooth`; keyword parameters via `loss_kwargs`.
- **Trainer**: early stopping (`patience`), `resume_from` a checkpoint, `mixed_precision`, `weight_decay`,
  `grad_clip_norm`, learning-rate schedule settings, `seed` / `deterministic` / `split_seed`, DataLoader workers,
  a CSV / JSON / plot training log (`log`), a live status file or callback and a stop hook.
- **Models**: `network='auto'` in `Predict` and `Trainer` takes the layout from the checkpoint; `Unet_v0_leaky`
  loads checkpoints of the older layout with LeakyReLU and a full-width `decode9`; `auto_pad` for any input size.
