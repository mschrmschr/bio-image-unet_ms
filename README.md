# Bio Image U-Net

Implementations of U-Net, Siam U-Net and 3D U-Net for biological image segmentation


## Installation
### PyPI
``pip install bio-image-unet``
### GitHub
``pip install git+https://github.com/danihae/bio-image-unet``

## Usage example
Import package with ``import bio_image_unet``

[iPython Notebook for getting started with U-Net](https://github.com/danihae/bio-image-unet/blob/master/using_unet.ipynb) \
[iPython Notebook for getting started with Siam U-Net](https://github.com/danihae/bio-image-unet/blob/master/using_siam_unet.ipynb)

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
