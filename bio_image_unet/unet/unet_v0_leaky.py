from torch import nn

from .unet import pad_to_multiple
from .unet_v0 import Unet_v0


class Unet_v0_leaky(Unet_v0):
    """
    Variant of `Unet_v0` used by some locally modified copies of this package, kept so that models
    trained with it can be loaded and fine-tuned.

    Same skip connections as `Unet_v0` (from the first convolution of each level: e1, e3, e5, e7),
    dropout 0.5 in the bottleneck and an extra `decode9` block, but:

    - LeakyReLU(0.1) instead of ReLU,
    - `decode9` keeps `n_filter` channels (in `Unet_v0` it narrows to 1),
    - the final 1x1 convolution maps `n_filter` channels to 1 (in `Unet_v0`: 1 to 1).

    Its checkpoints therefore do not load into `Unet_v0` (other shapes for `decode9` and `final`).
    `network_from_state_dict` tells the layouts apart. One input and one output channel only.

    Parameters
    ----------
    n_filter : int
        Number of convolutional filters in the first level
    in_channels, out_channels, dilation
        Accepted for the common network interface; only 1 is supported.
    auto_pad : bool
        As in `Unet`: pad inputs to a multiple of 16 and crop the output back (default False).
    """

    def __init__(self, n_filter=32, in_channels=1, out_channels=1, dilation=1, auto_pad=False, **kwargs):
        if (in_channels, out_channels, dilation) != (1, 1, 1):
            raise ValueError(f'Unet_v0_leaky supports in_channels=1, out_channels=1, dilation=1 only, got '
                             f'{in_channels}, {out_channels}, {dilation}')
        super().__init__(n_filter=n_filter)
        self.auto_pad = auto_pad
        self.decode9 = self.conv(n_filter, n_filter)
        self.final = nn.Sequential(nn.Conv2d(n_filter, 1, kernel_size=1, padding=0))

    def forward(self, x):
        if self.auto_pad:
            return pad_to_multiple(super().forward, x)
        return super().forward(x)

    def conv(self, in_channels, out_channels, kernel_size=3, dropout=0.0):
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(negative_slope=0.1, inplace=True),
            nn.Dropout2d(dropout),
        )


def network_from_state_dict(state_dict):
    """
    The network class a state dict was saved from: `Unet`, `AttentionUnet`, `Unet_v0` or `Unet_v0_leaky`.

    Decided from the parameter names and the shape of `decode9` (present only in the v0 layouts:
    1 output channel in `Unet_v0`, `n_filter` in `Unet_v0_leaky`). ReLU and LeakyReLU have no
    parameters, so a state dict cannot tell them apart beyond that shape.

    Parameters
    ----------
    state_dict : dict
        Model state dict, e.g. `torch.load(path)['state_dict']`
    """
    from .attention_unet import AttentionUnet
    from .unet import Unet

    keys = list(state_dict)
    if any(k.startswith('attention') for k in keys):
        return AttentionUnet
    decode9 = state_dict.get('decode9.0.weight')
    if decode9 is not None:
        return Unet_v0 if tuple(decode9.shape)[0] == 1 else Unet_v0_leaky
    return Unet
