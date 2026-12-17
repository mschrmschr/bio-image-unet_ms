"""
Optional image-only augmentations for DataProcess, and CLAHE as used in training and prediction.

The transforms work on uint8 images, (H, W) or (H, W, C), and draw their random parameters from the
transform's own generator (`py_random`, set by Compose(seed=...) in albumentations 1.4 and later), falling
back to Python's global generator in older versions.
"""
import random

import cv2
import numpy as np
from albumentations.core.transforms_interface import ImageOnlyTransform


def _to_uint8(arr):
    return np.clip(np.rint(arr), 0, 255).astype(np.uint8)


class _SeededImageOnlyTransform(ImageOnlyTransform):
    @property
    def _rng(self):
        return getattr(self, 'py_random', None) or random


class RandomGammaRange(_SeededImageOnlyTransform):
    """out = 255 (in / 255) ** gamma, gamma drawn uniformly from `gamma_limit`."""

    def __init__(self, gamma_limit=(0.7, 1.5), p=0.5):
        super().__init__(p=p)
        self.gamma_limit = tuple(gamma_limit)

    def get_params(self):
        return {'gamma': self._rng.uniform(*self.gamma_limit)}

    def apply(self, img, gamma=1.0, **params):
        return _to_uint8(255.0 * (img.astype(np.float32) / 255.0) ** gamma)

    def get_transform_init_args_names(self):
        return ('gamma_limit',)


class RandomIntensityRamp(_SeededImageOnlyTransform):
    """Linear intensity fall-off across the tile: multiplied by a ramp from 1 down to 1 - s in a random in-plane
    direction, s drawn from `strength_limit` (a stand-in for uneven illumination or signal loss with depth)."""

    def __init__(self, strength_limit=(0.0, 0.5), p=0.5):
        super().__init__(p=p)
        self.strength_limit = tuple(strength_limit)

    def get_params(self):
        return {'strength': self._rng.uniform(*self.strength_limit), 'angle': self._rng.uniform(0.0, 2.0 * np.pi)}

    def apply(self, img, strength=0.0, angle=0.0, **params):
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        t = yy * float(np.sin(angle)) + xx * float(np.cos(angle))
        span = float(t.max() - t.min())
        t = (t - t.min()) / span if span > 0 else t * 0.0
        ramp = 1.0 - strength * t
        if img.ndim == 3:
            ramp = ramp[..., None]
        return _to_uint8(img.astype(np.float32) * ramp)

    def get_transform_init_args_names(self):
        return ('strength_limit',)


class RandomAnisotropicBlur(_SeededImageOnlyTransform):
    """Gaussian blur with independently drawn sigmas (pixels) along x and y, both from `sigma_limit`."""

    def __init__(self, sigma_limit=(0.1, 2.0), p=0.5):
        super().__init__(p=p)
        self.sigma_limit = tuple(sigma_limit)

    def get_params(self):
        return {'sigma_x': self._rng.uniform(*self.sigma_limit), 'sigma_y': self._rng.uniform(*self.sigma_limit)}

    def apply(self, img, sigma_x=1.0, sigma_y=1.0, **params):
        out = cv2.GaussianBlur(img, (0, 0), sigmaX=max(sigma_x, 1e-3), sigmaY=max(sigma_y, 1e-3))
        return out.reshape(img.shape)  # cv2 drops a trailing channel axis of length 1

    def get_transform_init_args_names(self):
        return ('sigma_limit',)


class PoissonGaussianNoise(_SeededImageOnlyTransform):
    """Shot noise plus read noise: grey value 255 corresponds to N photons (N drawn from `photons_limit`;
    fewer photons = noisier), plus Gaussian noise with a standard deviation of `read_sigma` grey values."""

    def __init__(self, photons_limit=(50.0, 500.0), read_sigma=0.0, p=0.5):
        super().__init__(p=p)
        self.photons_limit = tuple(photons_limit)
        self.read_sigma = float(read_sigma)

    def get_params(self):
        return {'photons': self._rng.uniform(*self.photons_limit), 'noise_seed': self._rng.randrange(2 ** 31)}

    def apply(self, img, photons=100.0, noise_seed=0, **params):
        rng = np.random.RandomState(noise_seed)
        out = rng.poisson(img.astype(np.float64) / 255.0 * photons) / photons * 255.0
        if self.read_sigma > 0:
            out = out + rng.normal(0.0, self.read_sigma, img.shape)
        return _to_uint8(out)

    def get_transform_init_args_names(self):
        return ('photons_limit', 'read_sigma')


def apply_clahe_u8(img_u8, kernel_size=64, clip_limit=0.03):
    """CLAHE (skimage.exposure.equalize_adapthist) of one uint8 image (H, W); returns uint8.

    A fixed kernel size (not skimage's image-size dependent default) keeps the result comparable across
    images of different sizes."""
    from skimage import exposure

    out = exposure.equalize_adapthist(np.asarray(img_u8, dtype=np.float32) / 255.0, kernel_size=kernel_size,
                                      clip_limit=clip_limit)
    return (out * 255).astype(np.uint8)
