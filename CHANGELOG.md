# Changelog

## Unreleased (after 1.2.2)

Changes to the 2D U-Net (`bio_image_unet.unet`). New features are opt-in; details and examples in
[docs/training_options.md](docs/training_options.md).

### Fixed: these change training results

If you retrain with the same settings as before, results will differ because of these fixes.

- **Loss over the whole batch.** The loss was computed on `y_logits[ch]`, which selects batch sample `ch`, not
  channel `ch`. With one output channel only the first tile of every batch was trained on.
- **Validation loss.** Only the last validation batch was kept; it is now the mean over all batches.
- **Train and eval mode.** The model was never switched between `train()` and `eval()`, so during validation
  batch normalisation used the statistics of the validation batch and updated its running statistics with them.
- **Shuffling.** The training batches were shuffled only when `Trainer(seed=...)` was set; they are now always
  shuffled, and the seed only makes the order repeatable.
- **`dilate_mask`.** Positive values eroded the labels and negative values dilated them, the opposite of the
  docstring. Positive values now dilate, negative values erode.
- **`aug_factor=None`.** The dataset returned the image tile as the mask, and the tiles were channel-last.

### Fixed: errors

- Non-square tiles failed: the mask was reshaped with `dim_out[0]` twice, and augmentation rotated the tiles by 90
  degrees, swapping height and width. The rotation is now used for square tiles only.
- Prediction of test images during training needed `save_iter=True`; it now falls back to the best model.
- Out-of-memory handling in `multi_output_unet` and `multi_output_unet3d` used `torch.OutOfMemoryError`, which exists
  only from torch 2.5 on; it now uses `torch.cuda.OutOfMemoryError`.
- `DataProcess(seed=...)` did not make the augmentation reproducible with albumentations 1.4 and later; the seed is
  now passed to `Compose(seed=...)`.
- An empty training or validation set gave an unclear error; `Trainer` now says which set is too small.

### Added (all off by default)

- **Data:** validation held out before augmentation, by source image or group (`holdout_val`, `holdout_groups`);
  flips and four image augmentations (gamma, intensity ramp, anisotropic blur, Poisson-Gaussian noise; module
  `augmentations`); CLAHE (`use_clahe`), recorded in the checkpoint.
- **Losses:** `FocalTversky` (now with a clamp that keeps gradients finite), `ClampedFocalTversky`, `BCE_Tversky`
  (with `pos_weight`, label smoothing and spatially varying label smoothing), `corrected_smooth` for the Dice losses,
  keyword parameters via `loss_kwargs`.
- **Trainer:** `seed` and `deterministic`, `split_seed`, early stopping (`patience`), `resume_from`
  (with `reset_lr_on_resume`, `restore_scheduler_on_resume`), `mixed_precision`, `weight_decay`, `grad_clip_norm`,
  learning-rate schedule settings, DataLoader workers, `val_drop_last`, `kaiming_a`, `save_iter='improved'`,
  a training log (`log`, new module `utils.training_logger`), a live status file or callback and a stop hook,
  `cudnn_benchmark`, `network='auto'`.
- **Checkpoints** also store the optimizer, schedule and gradient-scaler state, the loss history, the training time,
  the network class, the preprocessing (clip threshold, CLAHE) and the training settings.
- **Predict:** `network='auto'` or `None` takes the network from the checkpoint; `clahe='auto'` applies the CLAHE
  used in training; a clear error when a checkpoint does not fit the chosen network.
- **Networks:** `Unet_v0_leaky` for checkpoints of the `Unet_v0` layout with LeakyReLU and a full-width `decode9`;
  `network_from_state_dict`; `auto_pad` in `Unet` and `Unet_v0_leaky`.

### Changed

- `Trainer.start()` returns a dict (`best_loss`, `last_epoch`, `train_loss`, `val_loss`) instead of nothing;
  `trainer.best_loss` is a float instead of a tensor.
