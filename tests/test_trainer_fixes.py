"""Regression tests for bugs in unet.Trainer / unet.DataProcess.

Each test pins one behaviour that was wrong before:
- the loss took y_logits[ch] (batch sample ch) instead of channel ch, so with one output channel
  only the first tile of every batch was trained on;
- the validation loss kept only the last batch;
- training never switched the model between train() and eval();
- the training mask was reshaped with dim_out[0] twice (non-square tiles failed);
- without augmentation the dataset returned the image tile as the mask;
- dilate_mask > 0 eroded the mask (and < 0 dilated it);
- augmentation rotated non-square tiles by 90 degrees (height and width swapped);
- the training data were shuffled only when a seed was set (tested in test_seeding.py).
"""
import numpy as np
import tifffile
import torch

from bio_image_unet.unet import DataProcess, Trainer, Unet


def _source(tmp_path, n=3, shape=(64, 64), seed=0):
    rng = np.random.RandomState(seed)
    img_dir, mask_dir = tmp_path / 'img', tmp_path / 'mask'
    img_dir.mkdir()
    mask_dir.mkdir()
    for i in range(n):
        tifffile.imwrite(img_dir / f'{i}.tif', (rng.rand(*shape) * 255).astype('uint8'))
        tifffile.imwrite(mask_dir / f'{i}.tif', ((rng.rand(*shape) > 0.5) * 255).astype('uint8'))
    return str(img_dir) + '/', str(mask_dir) + '/'


def _dataset(tmp_path, dim_out=(32, 32), aug_factor=2, dilate_mask=0, **kw):
    return DataProcess(_source(tmp_path, **kw), dim_out=dim_out, aug_factor=aug_factor, dilate_mask=dilate_mask,
                       data_path=str(tmp_path / 'data'))


def _trainer(tmp_path, dataset, **kw):
    return Trainer(dataset, num_epochs=1, network=Unet, batch_size=2, n_filter=4, device='cpu',
                   save_dir=str(tmp_path / 'save'), **kw)


class _Recorder(torch.nn.Module):
    """Stands in for the loss: records what it was given and returns a known value."""

    def __init__(self, model, values=None):
        super().__init__()
        self.model, self.values, self.calls = model, list(values or []), []

    def forward(self, logits, targets):
        self.calls.append((tuple(logits.shape), tuple(targets.shape), self.model.training))
        value = self.values.pop(0) if self.values else 0.5
        return logits.sum() * 0 + value


def test_loss_sees_every_sample_of_the_batch(tmp_path):
    trainer = _trainer(tmp_path, _dataset(tmp_path))
    trainer.criterion = _Recorder(trainer.model)
    trainer._Trainer__iterate(0, 'train')
    logits_shape, target_shape, training = trainer.criterion.calls[0]
    assert logits_shape[0] == trainer.batch_size == target_shape[0]
    assert logits_shape == target_shape
    assert training is True


def test_validation_loss_is_the_mean_over_all_batches(tmp_path):
    trainer = _trainer(tmp_path, _dataset(tmp_path), val_split=0.5)
    n_batches = len(trainer.val_loader)
    assert n_batches >= 2
    values = [float(i + 1) for i in range(n_batches)]
    trainer.criterion = _Recorder(trainer.model, values)
    val_loss = trainer._Trainer__iterate(0, 'val')
    assert abs(float(val_loss) - np.mean(values)) < 1e-6
    assert all(training is False for _, _, training in trainer.criterion.calls)


def test_non_square_tiles_train(tmp_path):
    # without augmentation: RandomRotate90 in DataProcess turns non-square tiles by 90 degrees
    dataset = _dataset(tmp_path, dim_out=(32, 48), shape=(64, 96), aug_factor=None)
    trainer = _trainer(tmp_path, dataset)
    trainer._Trainer__iterate(0, 'train')  # raised a view/shape error before


def test_without_augmentation_the_mask_is_the_mask(tmp_path):
    dataset = _dataset(tmp_path, aug_factor=None)
    for i in range(len(dataset)):
        sample = dataset[i]
        mask = sample['mask'].numpy()
        assert set(np.unique(mask)) <= {0.0, 1.0}  # a binary mask, not the grey-value image
        assert not np.array_equal(mask, sample['image'].numpy())
        assert sample['image'].shape == sample['mask'].shape == (1, 32, 32)


def test_test_prediction_without_save_iter(tmp_path):
    dataset = _dataset(tmp_path)
    test_dir = tmp_path / 'test'
    test_dir.mkdir()
    tifffile.imwrite(test_dir / 'probe.tif', (np.random.RandomState(1).rand(40, 40) * 255).astype('uint8'))
    result_dir = tmp_path / 'result'
    result_dir.mkdir()
    trainer = _trainer(tmp_path, dataset, save_name='model.pt')
    trainer.start(test_data_path=str(test_dir) + '/', result_path=str(result_dir) + '/', test_resize_dim=(32, 32))
    assert len(list(result_dir.glob('*.tif'))) == 1


def _foreground(tmp_path, dilate_mask):
    tmp_path.mkdir()
    dataset = _dataset(tmp_path, aug_factor=None, dilate_mask=dilate_mask)
    return sum(float(dataset[i]['mask'].sum()) for i in range(len(dataset)))


def test_positive_dilate_mask_grows_the_mask(tmp_path):
    as_drawn = _foreground(tmp_path / 'a', 0)
    assert _foreground(tmp_path / 'b', 1) > as_drawn > _foreground(tmp_path / 'c', -1)


def test_non_square_tiles_keep_their_shape_with_augmentation(tmp_path):
    dataset = _dataset(tmp_path, dim_out=(32, 48), shape=(64, 96), aug_factor=3)
    assert len(dataset) > 0
    for i in range(len(dataset)):
        sample = dataset[i]
        assert sample['image'].shape == sample['mask'].shape == (1, 32, 48)

