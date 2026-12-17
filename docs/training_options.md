# Optional training features (2D U-Net)

This page describes the options added to `bio_image_unet.unet` (`DataProcess`, `Trainer`, `Predict`, losses and
networks) since version 1.2.2. Every option is off by default: code that does not use them trains and predicts as
before, apart from the bug fixes listed in [CHANGELOG.md](../CHANGELOG.md). The docstrings of each class give the
same information in short form.

- [A full example](#a-full-example)
- [Data: DataProcess](#data-dataprocess)
- [Losses](#losses)
- [Training: Trainer](#training-trainer)
- [Checkpoints, resuming and logs](#checkpoints-resuming-and-logs)
- [Prediction: Predict](#prediction-predict)
- [Networks and older checkpoints](#networks-and-older-checkpoints)
- [Reproducibility](#reproducibility)

## A full example

```python
from bio_image_unet.unet import DataProcess, Trainer, Predict

data = DataProcess(('images/', 'labels/'), dim_out=(256, 256), data_path='tiles/', seed=0,
                   holdout_val=True,                 # validation = whole images, held out before augmentation
                   aug_flip=True, aug_gamma_limit=(0.7, 1.5), aug_poisson_photons=(50, 500),
                   use_clahe=True)
trainer = Trainer(data, num_epochs=100, save_dir='models/', save_name='model.pt', seed=0,
                  loss_function='BCE_Tversky', loss_params=(0.2, 0.8), loss_kwargs={'pos_weight': 10},
                  patience=10, mixed_precision=True, save_iter='improved', log=True)
result = trainer.start()      # {'best_loss', 'last_epoch', 'train_loss', 'val_loss'}
Predict('image.tif', 'result.tif', 'models/model.pt', network='auto')   # CLAHE applied as in training
```

## Data: DataProcess

### Validation held out before augmentation

By default the `Trainer` splits the finished, augmented tiles at random. Augmented copies of one tile can then end up
on both sides, which makes the validation loss look better than it is.

| Option | Default | Effect |
|---|---|---|
| `holdout_val` | `False` | `True`: a `val_split` share of the tiles is held out before augmentation, by whole source image. These tiles are never augmented and are listed in `dataset.val_indices`; the `Trainer` uses them as its validation set and ignores its own `val_split`. |
| `holdout_groups` | `None` | With `holdout_val`: a dict from source file name (with or without extension) to a group label. Images of one group (for example several crops or planes of the same field of view) go to the same side. Images not listed form their own group. |

If whole images (or groups) cannot reach 0.5 to 2 times the requested share, because there are too few or they are
too unequal in size, single tiles are held out instead. The chosen split is written to `<data_path>/split_info.json`;
the held-out tiles are stored in `<data_path>/val/`.

### Extra augmentations

All are off by default; the default augmentation pipeline is unchanged. They act on the image only, not the mask.

| Option | Example | Effect |
|---|---|---|
| `aug_flip` | `True` | Horizontal and vertical flips, p = 0.5 each (these also flip the mask) |
| `aug_gamma_limit` | `(0.7, 1.5)` | Gamma change, gamma drawn from the range |
| `aug_ramp_limit` | `(0, 0.5)` | Linear intensity fall-off across the tile, strength drawn from the range |
| `aug_aniso_blur_sigma` | `(0.1, 2)` | Gaussian blur with separate sigmas (pixels) in x and y |
| `aug_poisson_photons` | `(50, 500)` | Shot noise: grey value 255 corresponds to this many photons |
| `aug_read_noise_sigma` | `2.0` | With `aug_poisson_photons`: Gaussian read noise in grey values |

The transforms are also available on their own in `bio_image_unet.unet.augmentations` (`RandomGammaRange`,
`RandomIntensityRamp`, `RandomAnisotropicBlur`, `PoissonGaussianNoise`) for use in other albumentations pipelines.

### CLAHE

| Option | Default | Effect |
|---|---|---|
| `use_clahe` | `False` | Adaptive local contrast (CLAHE) on each normalised image |
| `clahe_kernel_size` | `64` | Kernel size in pixels (fixed, so results are comparable across image sizes) |
| `clahe_clip_limit` | `0.03` | Clip limit |

The `Trainer` records the CLAHE settings in the checkpoint, and `Predict(clahe='auto')` applies the same CLAHE, so
prediction cannot silently differ from training.

### Other changes

- `dilate_mask`: positive values dilate the labels, negative values erode them (see the changelog: this was reversed
  before).
- Non-square tiles (`dim_out=(h, w)` with `h != w`) now work with augmentation: the 90-degree rotation is used for
  square tiles only.

## Losses

Choose with `loss_function`; positional parameters go in `loss_params`, keyword parameters in `loss_kwargs`.

| `loss_function` | `loss_params` | Useful `loss_kwargs` |
|---|---|---|
| `'BCEDice'` (default) | `(alpha, beta)` weights of BCE and Dice | `corrected_smooth=True`: the smoothing term no longer rewards empty predictions on empty tiles |
| `'Tversky'`, `'logcoshTversky'` | `(alpha, beta)` | |
| `'FocalTversky'` | `(alpha, beta)` | `gamma` (default 4/3), `smooth`, `eps`: 1 - Tversky index is clamped to at least eps before the exponent, which keeps gradients finite |
| `'ClampedFocalTversky'` | `(alpha, beta)` | `gamma`, `smooth`, `ti_ceiling_eps` (default 1e-3) |
| `'BCE_Tversky'` | `(alpha, beta)` of the Tversky part | `bce_weight`, `tversky_weight` (0.5 each), `pos_weight` (weight of foreground pixels in the BCE), `label_smoothing`, `svls_sigma` (spatially varying label smoothing: targets are blurred near edges), `bce_focal_gamma` |

`alpha` weights false positives and `beta` false negatives; `beta > alpha` favours recall, which helps thin or sparse
structures. `svls_soften(targets, sigma)` is exported for use elsewhere.

## Training: Trainer

| Option | Default | Effect |
|---|---|---|
| `patience` | `None` | Early stopping after this many epochs without a lower validation loss |
| `mixed_precision` | `False` | float16 autocast with a gradient scaler, CUDA only; the loss is computed in float32 |
| `weight_decay` | `0.0` | Adam weight decay |
| `grad_clip_norm` | `None` | Clip the gradient norm to this value |
| `scheduler_patience`, `scheduler_factor`, `scheduler_min_lr`, `scheduler_threshold`, `scheduler_cooldown` | `4`, `0.1`, `0`, `1e-4`, `0` | Settings of the ReduceLROnPlateau schedule (defaults as before) |
| `split_seed` | `None` | Seed of the random train/validation split only |
| `num_workers`, `prefetch_factor` | `0`, `2` | DataLoader worker processes and batches loaded ahead per worker |
| `val_drop_last` | `True` | `False`: every validation tile counts, the loss is weighted per tile |
| `kaiming_a` | `0.0` | Negative slope for the He initialisation gain (0.1 matches LeakyReLU(0.1)) |
| `network` | `Unet` | A class, its name, or `'auto'`: the class of the checkpoint given by `resume_from` or `load_weights` |
| `save_iter` | `False` | `True`: save `model_epoch_<N>.pt` after every epoch; `'improved'`: only after epochs that lowered the validation loss |
| `log` | `False` | Write a per-epoch CSV log, a JSON summary and a plot of the loss curves (see below) |
| `status_file` | `False` | Keep `<save_name stem>_status.json` up to date during training (epoch, batch, losses), for monitoring a running job |
| `status_callback` | `None` | Called with the same status dict, for example by a GUI |
| `stop_requested` | `None` | A function checked after every epoch; returning `True` ends training after that epoch |
| `cudnn_benchmark` | `None` | Set `torch.backends.cudnn.benchmark` for this run (not together with `deterministic`) |

`Trainer` raises a clear error when the split leaves the training or validation set too small for one batch.
`start()` now returns a dict with `best_loss`, `last_epoch` and the training and validation loss of every epoch.

## Checkpoints, resuming and logs

Each saved checkpoint holds, besides the weights: the current optimizer, learning-rate schedule and gradient-scaler
state, the epoch, the training and validation loss history, the training time, the network class name
(`'network'`), the preprocessing used (`'preprocess'`: clip threshold and CLAHE), whether validation was held out
(`'holdout_val'`) and the training settings (`'training_settings'`).

| Option | Effect |
|---|---|
| `resume_from='models/model_epoch_12.pt'` | Continue a run: restores weights, optimizer, epoch counter, best loss and loss history, and goes on at epoch 13. `load_weights` instead starts a new run from the weights only. |
| `reset_lr_on_resume=True` | Start again at `lr` instead of the stored learning rate |
| `restore_scheduler_on_resume=True` | Also restore the schedule's counters and the gradient scaler |

Every file written with `save_iter=True` or `'improved'` is a valid resume point.

With `log=True`, three files named after `save_name` are written to `save_dir`: `<stem>_log.csv` (one row per
epoch: `epoch`, `train_loss`, `val_loss`, `learning_rate`, `epoch_time_s`, `gpu_memory_mb`, `is_best`), `<stem>_summary.json` and `<stem>_curves.png`. A resumed run
continues the same log. `bio_image_unet.utils.training_logger.compare_training_runs(log_dirs)` plots several runs side
by side.

## Prediction: Predict

| Option | Default | Effect |
|---|---|---|
| `network` | `'Unet'` | A class, its name, `'auto'` (taken from the checkpoint's weights) or `None` (the name stored in the checkpoint, else `'auto'`) |
| `clahe` | `'auto'` | `'auto'`: CLAHE as recorded in the checkpoint, none for other checkpoints; `(kernel_size, clip_limit)`: always; `None`: never |

A checkpoint that does not fit the chosen network class now gives an error that names the class it was saved from.

## Networks and older checkpoints

- `network_from_state_dict(state_dict)` returns the class a state dict was saved from: `Unet`, `AttentionUnet`,
  `Unet_v0` or `Unet_v0_leaky`.
- `Unet_v0_leaky` is a variant of `Unet_v0` with LeakyReLU(0.1), a `decode9` block that keeps `n_filter` channels and
  a final 1x1 convolution from `n_filter` channels to 1. It loads and fine-tunes checkpoints of that layout, which do
  not load into `Unet_v0`.
- `auto_pad=True` (in `Unet` and `Unet_v0_leaky`) pads inputs to a multiple of 16 and crops the output back, so any
  input size works.

## Reproducibility

- `DataProcess(seed=...)` makes the tiles and their augmentation reproducible (with albumentations 1.4 and later
  through `Compose(seed=...)`).
- `Trainer(seed=...)` seeds weight initialisation and the order of the training batches; `deterministic=True` also
  asks cuDNN for deterministic algorithms (slower; on CUDA it needs the `CUBLAS_WORKSPACE_CONFIG` environment
  variable set before the process starts). `split_seed` fixes the train/validation split on its own.
- The training batches are shuffled with or without a seed; the seed only makes the order repeatable.
