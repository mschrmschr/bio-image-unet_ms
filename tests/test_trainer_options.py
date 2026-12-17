"""Opt-in options of unet.Trainer: defaults are the previous behaviour, each option does what it says."""
import csv
import json
import os

import numpy as np
import pytest
import tifffile
import torch

from bio_image_unet.unet import DataProcess, Trainer, Unet, Unet_v0_leaky


@pytest.fixture
def dataset(tmp_path):
    rng = np.random.RandomState(0)
    img_dir, mask_dir = tmp_path / 'img', tmp_path / 'mask'
    img_dir.mkdir()
    mask_dir.mkdir()
    for i in range(3):
        tifffile.imwrite(img_dir / f'{i}.tif', (rng.rand(64, 64) * 255).astype('uint8'))
        tifffile.imwrite(mask_dir / f'{i}.tif', ((rng.rand(64, 64) > 0.5) * 255).astype('uint8'))
    return DataProcess((str(img_dir) + '/', str(mask_dir) + '/'), dim_out=(32, 32), aug_factor=2,
                       data_path=str(tmp_path / 'data'))  # 24 tiles


def _trainer(tmp_path, dataset, **kw):
    kw.setdefault('num_epochs', 1)
    return Trainer(dataset, network=kw.pop('network', Unet), batch_size=2, n_filter=4, device='cpu',
                   save_dir=str(tmp_path / 'save'), save_name='model.pt', **kw)


def _fake_losses(trainer, val_losses):
    """Replace the passes over the data by fixed losses (fast, and the losses are known)."""
    vals = list(val_losses)
    trainer._Trainer__iterate = lambda epoch, mode: 0.5 if mode == 'train' else vals.pop(0)


def test_defaults_are_the_previous_behaviour(tmp_path, dataset):
    t = _trainer(tmp_path, dataset)
    assert t.patience is None and t.use_amp is False and t.logger is None and t.status_path is None
    assert t.optimizer.param_groups[0]['weight_decay'] == 0
    assert (t.scheduler.patience, t.scheduler.factor, t.scheduler.cooldown) == (4, 0.1, 0)
    assert t.val_loader.drop_last is True and t.train_loader.drop_last is True
    t.start()
    assert sorted(os.listdir(tmp_path / 'save')) == ['model.pt']


def test_early_stopping(tmp_path, dataset):
    t = _trainer(tmp_path, dataset, num_epochs=20, patience=2)
    _fake_losses(t, [1.0, 0.9, 0.95, 0.96, 0.97, 0.98])
    summary = t.start()
    assert summary['last_epoch'] == 3  # best at epoch 1, no improvement in epochs 2 and 3
    assert summary['val_loss'] == [1.0, 0.9, 0.95, 0.96]


def test_stop_requested_and_status(tmp_path, dataset):
    seen = []
    t = _trainer(tmp_path, dataset, num_epochs=5, status_file=True, status_callback=seen.append,
                 stop_requested=lambda: True)
    summary = t.start()
    assert summary['last_epoch'] == 0
    with open(tmp_path / 'save' / 'model_status.json') as f:
        status = json.load(f)
    assert status['phase'] == 'stopped'
    assert {'train', 'val', 'epoch_complete', 'stopped'} <= {s['phase'] for s in seen}


def test_resume_continues_the_run(tmp_path, dataset):
    first = _trainer(tmp_path, dataset, num_epochs=2, save_iter=True, log=True)
    first.start()
    ckpt = torch.load(tmp_path / 'save' / 'model_epoch_1.pt', weights_only=False)
    assert len(ckpt['train_loss']) == len(ckpt['val_loss']) == 2 and 'scheduler' in ckpt

    resumed = _trainer(tmp_path, dataset, num_epochs=3, resume_from=str(tmp_path / 'save' / 'model_epoch_1.pt'),
                       log=True, restore_scheduler_on_resume=True)
    assert resumed.start_epoch == 2
    for name, p in resumed.model.state_dict().items():
        assert torch.equal(p, ckpt['state_dict'][name])
    summary = resumed.start()
    assert len(summary['val_loss']) == 3 and summary['val_loss'][:2] == ckpt['val_loss']
    with open(tmp_path / 'save' / 'model_log.csv') as f:
        assert [int(r['epoch']) for r in csv.DictReader(f)] == [0, 1, 2]
    assert (tmp_path / 'save' / 'model_summary.json').exists() and (tmp_path / 'save' / 'model_curves.png').exists()


def test_reset_lr_on_resume(tmp_path, dataset):
    first = _trainer(tmp_path, dataset, save_iter=True, lr=1e-3)
    first.optimizer.param_groups[0]['lr'] = 1e-6  # as if the schedule had lowered it
    first.start()
    path = str(tmp_path / 'save' / 'model_epoch_0.pt')
    assert _trainer(tmp_path, dataset, resume_from=path).optimizer.param_groups[0]['lr'] == pytest.approx(1e-6)
    assert _trainer(tmp_path, dataset, resume_from=path,
                    reset_lr_on_resume=True).optimizer.param_groups[0]['lr'] == pytest.approx(1e-3)
    with pytest.raises(ValueError):
        _trainer(tmp_path, dataset, resume_from=path, reset_lr_on_resume=True, restore_scheduler_on_resume=True)


def test_network_auto_from_load_weights(tmp_path, dataset):
    os.makedirs(tmp_path / 'save')
    legacy = Unet_v0_leaky(n_filter=4)
    torch.save({'state_dict': legacy.state_dict(), 'n_filter': 4}, tmp_path / 'save' / 'model.pt')
    t = _trainer(tmp_path, dataset, network='auto', load_weights=True)
    assert t.network is Unet_v0_leaky
    for name, p in t.model.state_dict().items():
        assert torch.equal(p, legacy.state_dict()[name])
    assert _trainer(tmp_path / 'other', dataset, network='auto').network is Unet


def test_split_seed_fixes_the_split(tmp_path, dataset):
    def val_indices(**kw):
        return list(_trainer(tmp_path, dataset, **kw).val_loader.dataset.indices)
    assert val_indices(split_seed=3) == val_indices(split_seed=3)
    assert val_indices(split_seed=3) != val_indices(split_seed=4)


def test_val_drop_last_false_counts_every_tile(tmp_path, dataset):
    t = _trainer(tmp_path, dataset, val_split=0.2, val_drop_last=False)  # 4 validation tiles ...
    t.val_loader = torch.utils.data.DataLoader(t.val_loader.dataset, batch_size=3)  # ... in batches of 3 and 1
    losses = iter([1.0, 5.0])
    t._loss = lambda logits, y: torch.tensor(next(losses))
    assert t._Trainer__iterate(0, 'val') == pytest.approx((3 * 1.0 + 1 * 5.0) / 4)


def test_too_few_validation_tiles_is_an_error(tmp_path, dataset):
    with pytest.raises(ValueError, match='validation'):
        _trainer(tmp_path, dataset, val_split=0.01)


def test_weight_decay_clipping_kaiming(tmp_path, dataset):
    t = _trainer(tmp_path, dataset, weight_decay=1e-4, grad_clip_norm=0.5, kaiming_a=0.1, num_workers=0)
    assert t.optimizer.param_groups[0]['weight_decay'] == 1e-4
    assert np.isfinite(t._Trainer__iterate(0, 'train'))


def test_mixed_precision_stays_off_without_cuda(tmp_path, dataset):
    with pytest.warns(RuntimeWarning, match='mixed_precision'):
        t = _trainer(tmp_path, dataset, mixed_precision=True)
    assert t.use_amp is False


@pytest.mark.skipif(not torch.cuda.is_available(), reason='needs CUDA')
def test_mixed_precision_on_cuda(tmp_path, dataset):
    t = Trainer(dataset, num_epochs=1, network=Unet, batch_size=2, n_filter=4, device='cuda',
                save_dir=str(tmp_path / 'save'), mixed_precision=True)
    assert t.use_amp is True
    t.start()
    ckpt = torch.load(tmp_path / 'save' / 'model.pt', weights_only=False)
    assert ckpt['scaler'] is not None and ckpt['training_settings']['mixed_precision'] is True


@pytest.mark.parametrize('save_iter, expected', [(True, ['model_epoch_0.pt', 'model_epoch_1.pt', 'model_epoch_2.pt']),
                                                 ('improved', ['model_epoch_0.pt', 'model_epoch_2.pt']),
                                                 (False, [])])
def test_save_iter(tmp_path, dataset, save_iter, expected):
    t = _trainer(tmp_path, dataset, num_epochs=3, save_iter=save_iter)
    _fake_losses(t, [1.0, 1.2, 0.8])  # epoch 1 does not improve
    t.start()
    assert sorted(f for f in os.listdir(tmp_path / 'save') if f.startswith('model_epoch')) == expected


def test_save_iter_rejects_other_values(tmp_path, dataset):
    with pytest.raises(ValueError, match='save_iter'):
        _trainer(tmp_path, dataset, save_iter='always')
