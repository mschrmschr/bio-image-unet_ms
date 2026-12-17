import torch
from torch import nn as nn
from torch.nn import functional as F


class BCELoss2d(nn.Module):
    """
    Binary Cross-Entropy Loss for 2D data.

    Parameters
    ----------
    weight : torch.Tensor, optional
        A manual rescaling weight given to the loss of each batch element.
    size_average : bool, optional
        By default, the losses are averaged over each loss element in the batch.
        If size_average is set to False, the losses are instead summed for each minibatch (default is True).
    """
    def __init__(self, weight=None, size_average=True):
        super(BCELoss2d, self).__init__()
        self.bce_loss = nn.BCEWithLogitsLoss(weight=weight, reduction='mean' if size_average else 'sum')

    def forward(self, logits, targets):
        """
        Forward pass.

        Parameters
        ----------
        logits : torch.Tensor
            The predicted outputs.
        targets : torch.Tensor
            The ground truth labels.

        Returns
        -------
        torch.Tensor
            The binary cross-entropy loss value.
        """
        return self.bce_loss(logits, targets)


class SoftDiceLoss(nn.Module):
    """
    Soft Dice Loss.

    Parameters
    ----------
    smooth : float, optional
        Smoothing factor to avoid division by zero (default is 1.0).
    corrected_smooth : bool, optional
        False (default): score = 2 (I + smooth) / (|P| + |T| + smooth), the original formula. Its score
        exceeds 1 when prediction and target are both (nearly) empty: an empty tile predicted empty gets a
        loss of -1, a perfect non-empty tile a loss above 0. True: score = (2 I + smooth) / (|P| + |T| +
        smooth), which is 1 (loss 0) for every perfect prediction, empty or not.
    """
    def __init__(self, smooth=1.0, corrected_smooth=False):
        super(SoftDiceLoss, self).__init__()
        self.smooth = smooth
        self.corrected_smooth = corrected_smooth

    def forward(self, logits, targets):
        """
        Forward pass.

        Parameters
        ----------
        logits : torch.Tensor
            The predicted outputs.
        targets : torch.Tensor
            The ground truth labels.

        Returns
        -------
        torch.Tensor
            The soft dice loss value.
        """
        probs = torch.sigmoid(logits)
        num = targets.size(0)
        m1 = probs.view(num, -1)
        m2 = targets.view(num, -1)
        intersection = (m1 * m2).sum(1)
        if self.corrected_smooth:
            score = (2. * intersection + self.smooth) / (m1.sum(1) + m2.sum(1) + self.smooth)
        else:
            score = 2. * (intersection + self.smooth) / (m1.sum(1) + m2.sum(1) + self.smooth)
        return 1 - score.mean()


class BCEDiceLoss(nn.Module):
    """
    Combines Binary Cross-Entropy Loss and Dice Loss.

    Parameters
    ----------
    alpha : float
        Weight for the Binary Cross-Entropy Loss component.
    beta : float
        Weight for the Dice Loss component.
    corrected_smooth : bool, optional
        Passed to SoftDiceLoss (default False, the original formula).
    """
    def __init__(self, alpha, beta, corrected_smooth=False):
        super(BCEDiceLoss, self).__init__()
        self.bce = BCELoss2d()
        self.dice = SoftDiceLoss(corrected_smooth=corrected_smooth)
        self.alpha = alpha
        self.beta = beta

    def forward(self, logits, targets):
        """
        Forward pass.

        Parameters
        ----------
        logits : torch.Tensor
            The predicted outputs.
        targets : torch.Tensor
            The ground truth labels.

        Returns
        -------
        torch.Tensor
            The combined loss value.
        """
        return self.alpha * self.bce(logits, targets) + self.beta * self.dice(logits, targets)


class logcoshDiceLoss(nn.Module):
    """
    Log-Cosh Dice Loss.

    Combines the Log-Cosh function with Dice Loss for improved stability.
    """
    def __init__(self):
        super(logcoshDiceLoss, self).__init__()
        self.dice = SoftDiceLoss()

    def forward(self, logits, targets):
        """
        Forward pass.

        Parameters
        ----------
        logits : torch.Tensor
            The predicted outputs.
        targets : torch.Tensor
            The ground truth labels.

        Returns
        -------
        torch.Tensor
            The Log-Cosh Dice loss value.
        """
        x = self.dice(logits, targets)
        return torch.log((torch.exp(x) + torch.exp(-x)) / 2)


class TverskyLoss(nn.Module):
    """
    Tversky Loss.

    Parameters
    ----------
    alpha : float, optional
        Weight of false positives (default is 0.5).
    beta : float, optional
        Weight of false negatives (default is 0.5).
    smooth : float, optional
        Smoothing factor to avoid division by zero (default is 1).
    """
    def __init__(self, alpha=0.5, beta=0.5, smooth=1):
        super(TverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, inputs, targets):
        """
        Forward pass.

        Parameters
        ----------
        inputs : torch.Tensor
            The predicted outputs.
        targets : torch.Tensor
            The ground truth labels.

        Returns
        -------
        torch.Tensor
            The Tversky loss value.
        """
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        # True Positives, False Positives & False Negatives
        TP = (inputs * targets).sum()
        FP = ((1 - targets) * inputs).sum()
        FN = (targets * (1 - inputs)).sum()

        Tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)

        return 1 - Tversky


class logcoshTverskyLoss(nn.Module):
    """
    Log-Cosh Tversky Loss.

    Parameters
    ----------
    alpha : float, optional
        Weight of false positives (default is 0.5).
    beta : float, optional
        Weight of false negatives (default is 0.5).
    smooth : float, optional
        Smoothing factor to avoid division by zero (default is 1).
    """
    def __init__(self, alpha=0.5, beta=0.5, smooth=1):
        super(logcoshTverskyLoss, self).__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, inputs, targets):
        """
        Forward pass.

        Parameters
        ----------
        inputs : torch.Tensor
            The predicted outputs.
        targets : torch.Tensor
            The ground truth labels.

        Returns
        -------
        torch.Tensor
            The log-cosh Tversky loss value.
        """
        inputs = torch.sigmoid(inputs)
        inputs = inputs.view(-1)
        targets = targets.view(-1)

        # True Positives, False Positives & False Negatives
        TP = (inputs * targets).sum()
        FP = ((1 - targets) * inputs).sum()
        FN = (targets * (1 - inputs)).sum()

        Tversky = (TP + self.smooth) / (TP + self.alpha * FP + self.beta * FN + self.smooth)

        return torch.log(torch.cosh(1 - Tversky))


def _tversky_index(logits, targets, alpha, beta, smooth):
    probs = torch.sigmoid(logits).reshape(-1)
    targets = targets.reshape(-1)
    TP = (probs * targets).sum()
    FP = ((1 - targets) * probs).sum()
    FN = (targets * (1 - probs)).sum()
    return (TP + smooth) / (TP + alpha * FP + beta * FN + smooth)


class FocalTverskyLoss(nn.Module):
    """
    Focal Tversky loss (Abraham & Khan 2019, arXiv:1810.07842): (1 - TI) ** (1 / gamma), with TI the
    Tversky index of the whole batch.

    gamma = 1 is the plain Tversky loss. gamma > 1 (the paper recommends 1 to 3, best 4/3) makes the loss
    steeper as TI approaches 1, so small remaining errors still give a gradient once the overlap is good.
    Note the exponent 1 / gamma, as in the paper; some public implementations use gamma, which inverts the
    effect.

    Parameters
    ----------
    alpha : float, optional
        Weight of false positives (default 0.5).
    beta : float, optional
        Weight of false negatives (default 0.5).
    gamma : float, optional
        Focusing parameter (default 4/3).
    smooth : float, optional
        Smoothing factor (default 1e-6).
    eps : float, optional
        1 - TI is clamped to at least eps before the exponent, so the gradient stays finite at TI = 1
        (default 1e-6).
    """
    def __init__(self, alpha=0.5, beta=0.5, gamma=4 / 3, smooth=1e-6, eps=1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth
        self.eps = eps

    def forward(self, inputs, targets):
        tversky = _tversky_index(inputs, targets, self.alpha, self.beta, self.smooth)
        return torch.clamp(1 - tversky, min=self.eps) ** (1 / self.gamma)


class ClampedFocalTverskyLoss(nn.Module):
    """
    Focal Tversky loss with the Tversky index capped at 1 - ti_ceiling_eps before the exponent. Above the
    cap the loss is constant (zero gradient), which bounds the steep gradient of FocalTverskyLoss near
    TI = 1 instead of only keeping it finite.

    Parameters
    ----------
    alpha, beta, gamma, smooth
        As in FocalTverskyLoss.
    ti_ceiling_eps : float, optional
        Distance of the cap below 1 (default 1e-3).
    """
    def __init__(self, alpha=0.5, beta=0.5, gamma=4 / 3, smooth=1e-6, ti_ceiling_eps=1e-3):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth
        self.ti_ceiling_eps = ti_ceiling_eps

    def forward(self, inputs, targets):
        tversky = _tversky_index(inputs, targets, self.alpha, self.beta, self.smooth)
        tversky = torch.clamp(tversky, max=1.0 - self.ti_ceiling_eps)
        return (1 - tversky) ** (1 / self.gamma)


def svls_soften(targets, sigma):
    """
    Spatially varying label smoothing: binary targets blurred with a Gaussian of `sigma` pixels.

    Unlike flat label smoothing, the targets stay (nearly) 0 or 1 inside objects and background and are
    softened only near object borders. `targets` of shape (B, H, W) or (B, 1, H, W); returned unchanged
    when sigma <= 0.
    """
    if sigma <= 0:
        return targets
    radius = max(1, int(round(3 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=targets.dtype, device=targets.device)
    kernel_1d = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    kernel_1d = kernel_1d / kernel_1d.sum()
    kernel = (kernel_1d[:, None] * kernel_1d[None, :]).view(1, 1, kernel_1d.numel(), kernel_1d.numel())
    squeeze = targets.dim() == 3
    x = targets.unsqueeze(1) if squeeze else targets
    with torch.no_grad():
        blurred = F.conv2d(F.pad(x, (radius, radius, radius, radius), mode='reflect'), kernel)
    return blurred.squeeze(1) if squeeze else blurred


class BCE_TverskyLoss(nn.Module):
    """
    Weighted sum of binary cross-entropy (on logits) and Tversky loss.

    The cross-entropy term keeps the predicted probabilities calibrated, the Tversky term weights false
    positives and false negatives for imbalanced data.

    Parameters
    ----------
    alpha, beta : float, optional
        Tversky weights of false positives and false negatives (default 0.5 each).
    bce_weight, tversky_weight : float, optional
        Weights of the two terms (default 0.5 each).
    pos_weight : float, optional
        Weight of positive pixels in the cross-entropy (> 1 penalises missed foreground more).
    label_smoothing : float, optional
        Flat label smoothing: targets t -> t (1 - eps) + eps / 2 (default 0, off).
    smooth : float, optional
        Tversky smoothing factor (default 1e-6).
    svls_sigma : float, optional
        > 0: spatially varying label smoothing with this sigma in pixels (see svls_soften) instead of flat
        smoothing; used only when label_smoothing is 0 (default 0, off).
    bce_focal_gamma : float, optional
        > 0: the per-pixel cross-entropy is weighted with (1 - p_t) ** gamma (focal loss, Lin et al. 2017),
        p_t computed against the unsmoothed target; down-weights pixels that are already right (default 0).
    """
    def __init__(self, alpha=0.5, beta=0.5, bce_weight=0.5, tversky_weight=0.5, pos_weight=None,
                 label_smoothing=0.0, smooth=1e-6, svls_sigma=0.0, bce_focal_gamma=0.0):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.bce_weight = bce_weight
        self.tversky_weight = tversky_weight
        self.smooth = smooth
        self.label_smoothing = float(label_smoothing)
        self.svls_sigma = float(svls_sigma)
        self.bce_focal_gamma = float(bce_focal_gamma)
        if pos_weight is not None:
            self.register_buffer('pos_weight', torch.tensor([float(pos_weight)]))
        else:
            self.pos_weight = None

    def forward(self, logits, targets):
        targets = targets.float()
        hard = targets
        if self.label_smoothing > 0:
            targets = targets * (1 - self.label_smoothing) + 0.5 * self.label_smoothing
        elif self.svls_sigma > 0:
            targets = svls_soften(targets, self.svls_sigma)

        pos_weight = self.pos_weight.to(logits.device) if self.pos_weight is not None else None
        if self.bce_focal_gamma > 0:
            per_pixel = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight, reduction='none')
            probs = torch.sigmoid(logits)
            p_t = torch.where(hard >= 0.5, probs, 1 - probs)
            bce = ((1 - p_t).clamp(min=0) ** self.bce_focal_gamma * per_pixel).mean()
        else:
            bce = F.binary_cross_entropy_with_logits(logits, targets, pos_weight=pos_weight)

        tversky = _tversky_index(logits, targets, self.alpha, self.beta, self.smooth)
        return self.bce_weight * bce + self.tversky_weight * (1 - tversky)
