import glob
import os
import random
import shutil
from skimage import morphology
from albumentations import (
    ShiftScaleRotate, Blur, MultiplicativeNoise,
    RandomBrightnessContrast, Compose, RandomRotate90, HorizontalFlip, VerticalFlip)

import inspect
import json

import numpy as np
import tifffile
import torch
from torch.utils.data import Dataset

from .augmentations import (PoissonGaussianNoise, RandomAnisotropicBlur, RandomGammaRange, RandomIntensityRamp,
                            apply_clahe_u8)


def _compose_seed(seed):
    """Keyword arguments that seed an albumentations Compose.

    From albumentations 1.4.x on, every transform draws from its own generators, which only
    Compose(seed=...) sets; seeding Python's and numpy's global generators no longer reaches them.
    Older versions have no `seed` argument and draw from the global generators instead.
    """
    if seed is None or 'seed' not in inspect.signature(Compose.__init__).parameters:
        return {}
    return {'seed': seed}


def _channels_first(tile):
    """(H, W, C) -> (C, H, W); a 2D tile is returned unchanged."""
    return np.ascontiguousarray(np.moveaxis(tile, -1, 0)) if tile.ndim == 3 else tile


class DataProcess(Dataset):
    """
    Class for training data generation (processing, splitting, augmentation)

    Creates training data object for network training

    1) Create folder structure for training data
    2) Move and preprocess training images
    3) Split input images into tiles
    4) Augment training data
    5) Create object of PyTorch Dataset class for training

    Parameters
    ----------
    source_dir : Tuple[str, str]
        Path of training data [images, labels]. Images need to be tif files.
    dim_out : Tuple[int, int]
        Resize dimensions of images for training
    aug_factor : int
        Factor of image augmentation
    data_path : str
        Base path of temporary directories for training data
    in_channels : int
        Number of input channels of training data
    out_channels : int
        Number of output channels of training data
    dilate_mask
        Radius of binary dilation of masks [-2, -1, 0, 1, 2]; negative values erode
    dilate_kernel : str
        Dilation kernel ('disk' or 'square')
    add_tile : int
        Add additional tile for splitting images into tiles with more overlapping tiles
    val_split : float
        Validation split for training
    invert : bool
        If True, greyscale binary labels is inverted
    skeletonize : bool
        If True, binary labels are skeletonized
    clip_threshold : Tuple[float, float]
        Clip thresholds for intensity normalization of images
    shiftscalerotate : [float, float, float]
        Shift, scale and rotate image during augmentation
    noise_lims : float
        Amplitude of Gaussian noise for image augmentation
    brightness_contrast : Tuple[float, float]
        Adapt brightness and contrast of images during augmentation
    create : bool, optional
        If False, existing data set in data_path is used
    seed : int, optional
        If set, seeds Python's and numpy's global RNGs before tile splitting and augmentation, making the
        generated dataset (including the augmentation pipeline) reproducible. Independent of any seed used
        later by Trainer, since this dataset is created once and baked to disk.
    holdout_val : bool, optional
        False (default): the Trainer splits the (augmented) tiles at random, so validation tiles can be
        augmented copies of training tiles and the validation loss is optimistic. True: a `val_split` share
        of the tiles is held out BEFORE augmentation, by whole source image (or group, see holdout_groups),
        is never augmented, and is listed in `val_indices`, which the Trainer uses as its validation set.
        If whole images cannot come within 0.5-2x of that share (too few or too unequal images), single
        tiles are held out instead. The split is written to <data_path>/split_info.json.
    holdout_groups : dict, optional
        With holdout_val: source file name (with or without extension) -> group label. Images of one group
        (e.g. several crops or planes of the same field of view) go to the same side. Unlisted images form
        their own group.
    aug_flip : bool, optional
        Add horizontal and vertical flips (p=0.5 each) to the augmentation (default False)
    aug_gamma_limit : Tuple[float, float], optional
        Add a gamma change, gamma drawn from this range, e.g. (0.7, 1.5) (default None: off)
    aug_ramp_limit : Tuple[float, float], optional
        Add a linear intensity fall-off across the tile, strength drawn from this range, e.g. (0, 0.5)
    aug_aniso_blur_sigma : Tuple[float, float], optional
        Add a Gaussian blur with separate sigmas (pixels) in x and y drawn from this range, e.g. (0.1, 2)
    aug_poisson_photons : Tuple[float, float], optional
        Add shot noise: grey value 255 corresponds to this many photons (drawn from the range), e.g. (50, 500)
    aug_read_noise_sigma : float, optional
        With aug_poisson_photons: Gaussian read noise in grey values (default 0)
    use_clahe : bool, optional
        Apply CLAHE (adaptive local contrast) to each normalised image (default False). Recorded in the
        checkpoint by the Trainer; Predict then applies the same CLAHE.
    clahe_kernel_size : int, optional
        CLAHE kernel size in pixels (default 64)
    clahe_clip_limit : float, optional
        CLAHE clip limit (default 0.03)
    """

    def __init__(self, source_dir, dim_out=(256, 256), aug_factor=10, data_path='../data/', in_channels=1,
                 out_channels=1, dilate_mask=0, dilate_kernel='disk', add_tile=0,
                 val_split=0.2, invert=False, skeletonize=False, clip_threshold=(0.2, 99.8), shiftscalerotate=(0, 0, 0),
                 noise_lims=(0.5, 1.2), brightness_contrast=(0.25, 0.25), blur_limit=(3, 7), create=True, seed=None,
                 holdout_val=False, holdout_groups=None, aug_flip=False, aug_gamma_limit=None, aug_ramp_limit=None,
                 aug_aniso_blur_sigma=None, aug_poisson_photons=None, aug_read_noise_sigma=0.0, use_clahe=False,
                 clahe_kernel_size=64, clahe_clip_limit=0.03):

        self.holdout_val = holdout_val
        self.holdout_groups = dict(holdout_groups or {})
        self.aug_flip = aug_flip
        self.aug_gamma_limit = aug_gamma_limit
        self.aug_ramp_limit = aug_ramp_limit
        self.aug_aniso_blur_sigma = aug_aniso_blur_sigma
        self.aug_poisson_photons = aug_poisson_photons
        self.aug_read_noise_sigma = aug_read_noise_sigma
        self.use_clahe = use_clahe
        self.clahe_kernel_size = clahe_kernel_size
        self.clahe_clip_limit = clahe_clip_limit
        self.seed = seed
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)

        self.source_dir = source_dir
        self.create = create
        self.data_path = data_path
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.dim_out = dim_out
        self.skeletonize = skeletonize
        self.invert = invert
        self.clip_threshold = clip_threshold
        self.add_tile = add_tile
        self.aug_factor = aug_factor
        self.shiftscalerotate = shiftscalerotate
        self.brightness_contrast = brightness_contrast
        self.noise_lims = noise_lims
        self.dilate_mask = dilate_mask
        self.dilate_kernel = dilate_kernel
        self.blur_limit = blur_limit
        self.val_split = val_split
        self.mode = 'train'

        self.__make_dirs()
        if create:
            self.__move_and_edit()
            self.__merge_images()
            self.__split()
            if self.aug_factor is not None:
                self.__augment()

        # training tiles first (indices 0 .. n_train - 1), then held-out validation tiles
        train_dir = self.aug_image_path if self.aug_factor is not None else self.split_image_path
        self._n_train = len(os.listdir(train_dir))
        self.val_indices = None
        if self.holdout_val and os.path.isfile(self.split_info_path):
            n_val = len(os.listdir(self.val_image_path))
            self.val_indices = list(range(self._n_train, self._n_train + n_val))

    def __make_dirs(self):
        self.image_path = self.data_path + '/image/'
        self.mask_path = self.data_path + '/mask/'
        self.merge_path = self.data_path + '/merge/'
        self.split_merge_path = self.data_path + '/split/merge/'
        self.split_image_path = self.data_path + '/split/image/'
        self.split_mask_path = self.data_path + '/split/mask/'
        self.aug_image_path = self.data_path + '/augmentation/aug_image/'
        self.aug_mask_path = self.data_path + '/augmentation/aug_mask/'
        self.val_image_path = self.data_path + '/val/image/'
        self.val_mask_path = self.data_path + '/val/mask/'
        self.split_info_path = self.data_path + '/split_info.json'

        # delete old files
        if self.create:
            try:
                shutil.rmtree(self.data_path)
            except:
                pass
        # make folders
        os.makedirs(self.image_path, exist_ok=True)
        os.makedirs(self.mask_path, exist_ok=True)
        os.makedirs(self.merge_path, exist_ok=True)
        os.makedirs(self.split_merge_path, exist_ok=True)
        os.makedirs(self.split_image_path, exist_ok=True)
        os.makedirs(self.split_mask_path, exist_ok=True)
        os.makedirs(self.aug_image_path, exist_ok=True)
        os.makedirs(self.aug_mask_path, exist_ok=True)
        if self.holdout_val:
            os.makedirs(self.val_image_path, exist_ok=True)
            os.makedirs(self.val_mask_path, exist_ok=True)

    def __move_and_edit(self):
        # create image data
        files_image = [f for f in glob.glob(self.source_dir[0] + '*')
                       if f.lower().endswith(('.tif', '.tiff')) and not os.path.basename(f).startswith('.')]
        for file_i in files_image:
            img_i = tifffile.imread(file_i).astype(np.float32)
            # clip and normalize (0,255)
            img_i = np.clip(img_i, a_min=np.nanpercentile(img_i, self.clip_threshold[0]),
                            a_max=np.percentile(img_i, self.clip_threshold[1]))
            img_i = (img_i - np.nanmin(img_i)) / (np.nanmax(img_i) - np.nanmin(img_i)) * 255
            img_i = img_i.astype('uint8')
            save_i = os.path.splitext(os.path.basename(file_i))[0]
            save_i = save_i.replace(' ', '_')
            if len(img_i.shape) == 2:
                img_i = np.expand_dims(img_i, 0)
            if self.use_clahe:
                img_i = np.stack([apply_clahe_u8(ch, self.clahe_kernel_size, self.clahe_clip_limit) for ch in img_i])
            tifffile.imwrite(self.image_path + save_i + '.tif', img_i)
        # create masks
        files_mask = [f for f in glob.glob(self.source_dir[1] + '*')
                      if f.lower().endswith(('.tif', '.tiff')) and not os.path.basename(f).startswith('.')]
        print('%s files found' % len(files_mask))
        for file_i in files_mask:
            mask_i = tifffile.imread(file_i)
            if len(mask_i.shape) == 2:
                mask_i = np.expand_dims(mask_i, 0)
            for j, ch_j in enumerate(mask_i):  # iterate channels
                if self.skeletonize:
                    ch_j = ch_j > 1
                    ch_j = morphology.skeletonize(ch_j) * 255
                if self.dilate_kernel == 'disk':
                    kernel = morphology.disk
                elif self.dilate_kernel == 'square':
                    kernel = morphology.square
                else:
                    raise ValueError(f'Dilate kernel {self.dilate_kernel} unknown!')
                if self.dilate_mask > 0:
                    ch_j = morphology.dilation(ch_j, kernel(self.dilate_mask))
                elif self.dilate_mask < 0:
                    ch_j = morphology.erosion(ch_j, kernel(-self.dilate_mask))
                if self.invert:
                    ch_j = 255 - ch_j
                mask_i[j] = ch_j
            mask_i = mask_i.astype('uint8')
            save_i = os.path.splitext(os.path.basename(file_i))[0]
            save_i = save_i.replace(' ', '_')
            tifffile.imwrite(self.mask_path + save_i + '.tif', mask_i.astype('int8'))

    def __merge_images(self):
        self.mask_files = glob.glob(self.data_path + '/mask/*.tif')
        self.image_files = glob.glob(self.data_path + '/image/*.tif')

        if len(self.mask_files) != len(self.image_files):
            raise ValueError('Number of ground truth does not match number of image stacks')

        self._merge_sources = []  # source file name (without extension) of merge/<i>.tif
        self._merge_shapes = []
        for i, file_i in enumerate(self.mask_files):
            basename_i = os.path.basename(file_i)
            self._merge_sources.append(os.path.splitext(basename_i)[0])
            mask_i = tifffile.imread(self.data_path + '/mask/' + basename_i)
            img_i = tifffile.imread(self.data_path + '/image/' + basename_i)
            merge = np.zeros((mask_i.shape[1], mask_i.shape[2], mask_i.shape[0] + img_i.shape[0]))
            merge[:, :, :mask_i.shape[0]] = np.moveaxis(mask_i, 0, 2)
            merge[:, :, mask_i.shape[0]:] = np.moveaxis(img_i, 0, 2)
            merge = merge.astype('uint8')
            self._merge_shapes.append(merge.shape[:2])
            tifffile.imwrite(self.merge_path + str(i) + '.tif', merge)

    def _tile_starts(self, dim_in):
        """Start rows and columns of the tiles of a (padded) image of shape dim_in: evenly spaced, the last
        tile ending at the image border, so the tiles cover the whole image."""
        N_x = int(np.ceil(dim_in[0] / self.dim_out[0]))
        N_y = int(np.ceil(dim_in[1] / self.dim_out[1]))
        N_x += self.add_tile if N_x > 1 else 0
        N_y += self.add_tile if N_y > 1 else 0
        X_start = np.linspace(0, dim_in[0] - self.dim_out[0], N_x).astype('int16')
        Y_start = np.linspace(0, dim_in[1] - self.dim_out[1], N_y).astype('int16')
        return X_start, Y_start

    def _group_of(self, source):
        names = {os.path.splitext(k)[0].replace(' ', '_'): v for k, v in self.holdout_groups.items()}
        return str(names.get(source, source))

    def _choose_val_tiles(self):
        """(merge index, row, column) of the tiles held out for validation; writes split_info.json."""
        if not self.val_split or not 0 < self.val_split < 1:
            raise ValueError(f'holdout_val needs 0 < val_split < 1, got {self.val_split}')
        tiles_of = {}
        for i, (source, shape) in enumerate(zip(self._merge_sources, self._merge_shapes)):
            padded = (max(shape[0], self.dim_out[0]), max(shape[1], self.dim_out[1]))
            X_start, Y_start = self._tile_starts(padded)
            tiles_of.setdefault(self._group_of(source), []).extend(
                (i, j, k) for j in range(len(X_start)) for k in range(len(Y_start)))
        total = sum(len(t) for t in tiles_of.values())
        if total < 2:
            raise ValueError(f'holdout_val needs at least 2 tiles, got {total}')
        target = self.val_split * total
        rng = random.Random(self.seed if self.seed is not None else 0)

        # whole groups, in a seeded order, as long as each brings the held-out share closer to val_split
        order = sorted(tiles_of)
        rng.shuffle(order)
        chosen, taken = [], 0
        for group in order:
            if len(chosen) == len(order) - 1:
                break
            count = len(tiles_of[group])
            if abs(taken + count - target) < abs(taken - target) or (not chosen and count <= 2 * target):
                chosen.append(group)
                taken += count
        if chosen and 0.5 * target <= taken <= 2 * target:
            mode = 'groups'
            val_tiles = {t for g in chosen for t in tiles_of[g]}
        else:  # too few or too unequal groups: single tiles, still never augmented
            mode = 'tiles'
            chosen = []
            all_tiles = sorted(t for ts in tiles_of.values() for t in ts)
            val_tiles = set(rng.sample(all_tiles, min(max(1, int(round(target))), total - 1)))
        with open(self.split_info_path, 'w') as f:
            json.dump({'held_out': mode, 'val_split': self.val_split, 'seed': self.seed, 'val_groups': sorted(chosen),
                       'n_val_tiles': len(val_tiles), 'n_train_tiles': total - len(val_tiles),
                       'val_share': round(len(val_tiles) / total, 4)}, f, indent=2)
        print(f'Held out for validation: {len(val_tiles)} of {total} tiles, by {mode}'
              + (f' ({len(chosen)} of {len(order)} groups)' if mode == 'groups' else ''))
        return val_tiles

    def __split(self):
        self.merges = glob.glob(self.merge_path + '*.tif')
        val_tiles = self._choose_val_tiles() if self.holdout_val else set()
        n = m = 0
        for i in range(len(self.merges)):
            merge = tifffile.imread(self.merge_path + str(i) + '.tif')
            dim_in = merge.shape
            # padding if dim_in < dim_out
            x_gap = max(0, self.dim_out[0] - dim_in[0])
            y_gap = max(0, self.dim_out[1] - dim_in[1])
            merge = np.pad(merge, ((0, x_gap), (0, y_gap), (0, 0)), 'reflect')
            # starting indices of patches
            X_start, Y_start = self._tile_starts(merge.shape)
            for j in range(len(X_start)):
                for k in range(len(Y_start)):
                    patch_ij = merge[X_start[j]:X_start[j] + self.dim_out[0], Y_start[k]:Y_start[k] + self.dim_out[1],
                               :]
                    mask_ij = patch_ij[:, :, :self.out_channels]
                    image_ij = patch_ij[:, :, self.out_channels:]
                    if (i, j, k) in val_tiles:  # held out: not augmented, not in the training tiles
                        tifffile.imwrite(self.val_mask_path + f'{m}.tif', mask_ij)
                        tifffile.imwrite(self.val_image_path + f'{m}.tif', image_ij)
                        m += 1
                        continue
                    tifffile.imwrite(self.split_merge_path + f'{n}.tif', patch_ij)
                    tifffile.imwrite(self.split_mask_path + f'{n}.tif', mask_ij)
                    tifffile.imwrite(self.split_image_path + f'{n}.tif', image_ij)
                    n += 1

    def __augment(self, p=0.8):
        # optional transforms are added only when switched on, so the default pipeline is unchanged
        # 90-degree rotations would swap height and width of non-square tiles
        transforms = [RandomRotate90(p=1.0)] if self.dim_out[0] == self.dim_out[1] else []
        transforms += [
            ShiftScaleRotate(self.shiftscalerotate[0], self.shiftscalerotate[1], self.shiftscalerotate[2]),
        ]
        if self.aug_flip:
            transforms += [HorizontalFlip(p=0.5), VerticalFlip(p=0.5)]
        transforms.append(RandomBrightnessContrast(brightness_limit=self.brightness_contrast[0],
                                                   contrast_limit=self.brightness_contrast[1], p=0.5))
        if self.aug_gamma_limit is not None:
            transforms.append(RandomGammaRange(self.aug_gamma_limit, p=0.5))
        if self.aug_ramp_limit is not None:
            transforms.append(RandomIntensityRamp(self.aug_ramp_limit, p=0.5))
        transforms.append(Blur(blur_limit=self.blur_limit, always_apply=False, p=0.2))
        if self.aug_aniso_blur_sigma is not None:
            transforms.append(RandomAnisotropicBlur(self.aug_aniso_blur_sigma, p=0.3))
        transforms.append(MultiplicativeNoise(multiplier=self.noise_lims, elementwise=True, p=0.3))
        if self.aug_poisson_photons is not None:
            transforms.append(PoissonGaussianNoise(self.aug_poisson_photons, self.aug_read_noise_sigma, p=0.5))
        aug_pipeline = Compose(transforms=transforms, p=p, **_compose_seed(self.seed))

        patches_image = glob.glob(self.split_image_path + '*.tif')
        patches_mask = glob.glob(self.split_mask_path + '*.tif')
        n_patches = len(patches_image)
        k = 0
        for i in range(n_patches):
            image_i = tifffile.imread(patches_image[i])
            mask_i = tifffile.imread(patches_mask[i])

            data_i = {'image': image_i, 'mask': mask_i}
            data_aug_i = np.asarray([aug_pipeline(**data_i) for _ in range(self.aug_factor)])
            imgs_aug_i = np.asarray([data_aug_i[j]['image'] for j in range(self.aug_factor)])
            masks_aug_i = np.asarray([data_aug_i[j]['mask'] for j in range(self.aug_factor)])

            for j in range(self.aug_factor):
                tifffile.imwrite(self.aug_image_path + f'{k}.tif', np.moveaxis(imgs_aug_i[j], 2, 0))
                tifffile.imwrite(self.aug_mask_path + f'{k}.tif', np.moveaxis(masks_aug_i[j], 2, 0))
                k += 1
        print(f'Number of training images: {k}')

    def __len__(self):
        return self._n_train + (len(self.val_indices) if self.val_indices is not None else 0)

    def __getitem__(self, idx):
        if idx >= self._n_train:  # a held-out validation tile, stored channel-last like the split tiles
            midname = f'{idx - self._n_train}.tif'
            image_0 = _channels_first(tifffile.imread(self.val_image_path + midname)).astype('float32') / 255
            mask_0 = _channels_first(tifffile.imread(self.val_mask_path + midname)).astype('float32') / 255
            return {'image': torch.from_numpy(image_0), 'mask': torch.from_numpy(mask_0)}
        imgname = str(idx) + '.tif'
        midname = os.path.basename(imgname)
        if self.aug_factor is not None:
            image_0 = tifffile.imread(self.aug_image_path + midname).astype('float32') / 255
            mask_0 = tifffile.imread(self.aug_mask_path + midname).astype('float32') / 255
        else:
            # split tiles are stored channel-last (H, W, C); augmented tiles channel-first, as the Trainer expects
            image_0 = _channels_first(tifffile.imread(self.split_image_path + midname)).astype('float32') / 255
            mask_0 = _channels_first(tifffile.imread(self.split_mask_path + midname)).astype('float32') / 255
        image = torch.from_numpy(image_0)
        mask = torch.from_numpy(mask_0)
        del image_0, mask_0
        sample = {'image': image, 'mask': mask}
        return sample
