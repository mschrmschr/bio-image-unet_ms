"""Loading checkpoints of the different 2D U-Net layouts: Unet_v0_leaky and network_from_state_dict.

The reference network below is written out independently of the package (skips from the first convolution
of each level, LeakyReLU(0.1), dropout 0.5 in the bottleneck, decode9 keeping n_filter channels, final 1x1
convolution from n_filter to 1). A checkpoint saved from it, in the plain format such tools write (weights
and n_filter, no network name, no channel counts), must load into Unet_v0_leaky and give the same output.
"""
import numpy as np
import pytest
import torch
from torch import nn

from bio_image_unet.unet import (AttentionUnet, Predict, Unet, Unet_v0, Unet_v0_leaky,
                                 network_from_state_dict)


class _ReferenceLegacyUnet(nn.Module):
    def __init__(self, n):
        super().__init__()

        def conv(i, o, dropout=0.0):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1, bias=True), nn.BatchNorm2d(o),
                                 nn.LeakyReLU(0.1, inplace=True), nn.Dropout2d(dropout))

        self.encode1, self.encode2, self.maxpool1 = conv(1, n), conv(n, n), nn.MaxPool2d(2)
        self.encode3, self.encode4, self.maxpool2 = conv(n, 2 * n), conv(2 * n, 2 * n), nn.MaxPool2d(2)
        self.encode5, self.encode6, self.maxpool3 = conv(2 * n, 4 * n), conv(4 * n, 4 * n), nn.MaxPool2d(2)
        self.encode7, self.encode8, self.maxpool4 = conv(4 * n, 8 * n), conv(8 * n, 8 * n), nn.MaxPool2d(2)
        self.middle_conv1, self.middle_conv2 = conv(8 * n, 16 * n), conv(16 * n, 16 * n, dropout=0.5)
        self.up1 = nn.ConvTranspose2d(16 * n, 8 * n, 2, stride=2)
        self.up2 = nn.ConvTranspose2d(8 * n, 4 * n, 2, stride=2)
        self.up3 = nn.ConvTranspose2d(4 * n, 2 * n, 2, stride=2)
        self.up4 = nn.ConvTranspose2d(2 * n, n, 2, stride=2)
        self.decode1, self.decode2 = conv(16 * n, 8 * n), conv(8 * n, 8 * n)
        self.decode3, self.decode4 = conv(8 * n, 4 * n), conv(4 * n, 4 * n)
        self.decode5, self.decode6 = conv(4 * n, 2 * n), conv(2 * n, 2 * n)
        self.decode7, self.decode8, self.decode9 = conv(2 * n, n), conv(n, n), conv(n, n)
        self.final = nn.Sequential(nn.Conv2d(n, 1, 1))

    def forward(self, x):
        e1 = self.encode1(x)
        e3 = self.encode3(self.maxpool1(self.encode2(e1)))
        e5 = self.encode5(self.maxpool2(self.encode4(e3)))
        e7 = self.encode7(self.maxpool3(self.encode6(e5)))
        mid = self.middle_conv2(self.middle_conv1(self.maxpool4(self.encode8(e7))))
        d = self.decode2(self.decode1(torch.cat((self.up1(mid), e7), 1)))
        d = self.decode4(self.decode3(torch.cat((self.up2(d), e5), 1)))
        d = self.decode6(self.decode5(torch.cat((self.up3(d), e3), 1)))
        d = self.decode9(self.decode8(self.decode7(torch.cat((self.up4(d), e1), 1))))
        logits = self.final(d)
        return torch.sigmoid(logits), logits


def _randomised(model, seed=0):
    """Random weights and BatchNorm statistics, so a wrong mapping cannot pass by accident."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, t in model.state_dict().items():
            if t.dtype.is_floating_point:
                t.copy_(torch.rand(t.shape, generator=g) + 0.5 if 'running_var' in name
                        else torch.randn(t.shape, generator=g) * 0.2)
    return model.eval()


@pytest.mark.parametrize('cls', [Unet, AttentionUnet, Unet_v0, Unet_v0_leaky])
def test_layout_is_recognised(cls):
    assert network_from_state_dict(cls(n_filter=4).state_dict()) is cls


def test_legacy_checkpoint_loads_and_gives_the_same_output():
    reference = _randomised(_ReferenceLegacyUnet(4))
    model = Unet_v0_leaky(n_filter=4)
    model.load_state_dict(reference.state_dict(), strict=True)
    model.eval()
    x = torch.rand(2, 1, 32, 32, generator=torch.Generator().manual_seed(1))
    with torch.no_grad():
        p_ref, l_ref = reference(x)
        p, logits = model(x)
    assert torch.equal(logits, l_ref)
    assert torch.equal(p, p_ref)


def test_legacy_checkpoint_does_not_load_into_unet_v0():
    with pytest.raises(RuntimeError):
        Unet_v0(n_filter=4).load_state_dict(_ReferenceLegacyUnet(4).state_dict())


def test_only_single_channel():
    with pytest.raises(ValueError):
        Unet_v0_leaky(n_filter=4, in_channels=2)


def _legacy_checkpoint(tmp_path):
    path = tmp_path / 'legacy.pth'
    torch.save({'state_dict': _randomised(_ReferenceLegacyUnet(4)).state_dict(), 'n_filter': 4}, path)
    return str(path)


def test_predict_auto_detects_the_layout(tmp_path):
    img = (np.random.RandomState(0).rand(40, 40) * 255).astype('float32')
    out = tmp_path / 'out.tif'
    Predict(img, str(out), _legacy_checkpoint(tmp_path), network='auto', resize_dim=(32, 32),
            show_progress=False, device='cpu')
    assert out.exists()


def test_predict_names_the_layout_when_the_network_is_wrong(tmp_path):
    img = (np.random.RandomState(0).rand(40, 40) * 255).astype('float32')
    with pytest.raises(RuntimeError, match='Unet_v0_leaky'):
        Predict(img, str(tmp_path / 'out.tif'), _legacy_checkpoint(tmp_path), network='Unet',
                resize_dim=(32, 32), show_progress=False, device='cpu')


@pytest.mark.parametrize('cls', [Unet, Unet_v0_leaky])
def test_auto_pad(cls):
    torch.manual_seed(0)
    model = _randomised(cls(n_filter=4, auto_pad=True))
    x = torch.rand(1, 1, 40, 52, generator=torch.Generator().manual_seed(3))
    with torch.no_grad():
        probs, logits = model(x)
        assert probs.shape == logits.shape == (1, 1, 40, 52)
        model.auto_pad = False
        padded = torch.nn.functional.pad(x, (0, 12, 0, 8))
        assert torch.equal(model(padded)[1][..., :40, :52], logits)  # = padding by hand
        with pytest.raises((RuntimeError, ValueError)):
            model(x)  # without auto_pad a non-multiple of 16 fails
