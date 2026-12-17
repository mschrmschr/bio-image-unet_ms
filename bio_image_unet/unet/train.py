import contextlib
import datetime
import functools
import glob
import json
import os
import platform
import random
import time
import warnings
from typing import Union

import numpy as np
import tifffile
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset, random_split
from tqdm import tqdm

from .losses import (BCEDiceLoss, BCE_TverskyLoss, ClampedFocalTverskyLoss, FocalTverskyLoss, TverskyLoss,
                     logcoshTverskyLoss)
from .predict import Predict, _NETWORKS
from .unet import Unet
from .unet_v0_leaky import network_from_state_dict
from ..utils import init_weights, get_device

# loss_function names -> classes; loss_params are passed positionally, loss_kwargs by name
LOSSES = {'BCEDice': BCEDiceLoss, 'Tversky': TverskyLoss, 'logcoshTversky': logcoshTverskyLoss,
          'FocalTversky': FocalTverskyLoss, 'ClampedFocalTversky': ClampedFocalTverskyLoss,
          'BCE_Tversky': BCE_TverskyLoss}


def _grad_scaler(enabled):
    # torch.amp.GradScaler (device-agnostic) exists from torch 2.3 on; torch.cuda.amp.GradScaler before
    if hasattr(torch.amp, 'GradScaler'):
        return torch.amp.GradScaler('cuda', enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


class Trainer:
    """
    Class for training of neural network. Creates trainer object, training is started with .start().

    Every option below `loss_kwargs` is off (or at the previous behaviour) by default.

    Parameters
    ----------
    dataset
        Training data, object of PyTorch Dataset class
    num_epochs : int
        Number of training epochs
    network : class or str
        Network class (Default Unet), its name, or 'auto': the class of the checkpoint given by `resume_from` or
        `load_weights` (Unet when there is none), see `network_from_state_dict`
    batch_size : int
        Batch size for training
    lr : float
        Learning rate
    in_channels : int
        Number of input channels
    out_channels : int
        Number of output channels
    channel_weights : list
        List of loss weights for each channel
    n_filter : int
        Number of convolutional filters in first layer
    val_split : float
        Validation split (ignored when the dataset holds out its own validation tiles: `dataset.val_indices`,
        see DataProcess(holdout_val=True))
    save_dir : str
        Path of directory to save trained networks
    save_name : str
        Base name for saving trained networks
    save_iter : bool or 'improved'
        If True, network state is saved after each epoch (model_epoch_<N>.pt); 'improved': only after epochs
        that lowered the validation loss (every such file is a valid resume point, at a fraction of the disk
        space)
    load_weights : str, optional
        If not None, network state is loaded before training
    loss_function : str
        Loss function ('BCEDice', 'Tversky', 'logcoshTversky', 'FocalTversky', 'ClampedFocalTversky' or
        'BCE_Tversky'; see losses.py)
    loss_params : tuple
        Positional parameters of the loss function, depends on chosen loss function
    device : torch.device or str, optional
        Device to run the pytorch model on, defaults to 'auto', which selects CUDA or MPS if available.
    seed : int, optional
        If set, seeds Python's, numpy's and torch's global RNGs before the model is constructed, and seeds
        the training DataLoader's shuffling, making weight init and batch order reproducible. Independent of
        any seed used earlier by DataProcess to build the dataset.
    deterministic : bool
        If True (and seed is set), additionally configures cuDNN/torch for deterministic algorithms. This can
        reduce performance and, on CUDA, also requires the CUBLAS_WORKSPACE_CONFIG environment variable to be
        set before the process starts.
    loss_kwargs : dict, optional
        Keyword parameters of the loss function, e.g. {'corrected_smooth': True} for 'BCEDice' or
        {'pos_weight': 20, 'svls_sigma': 1.0} for 'BCE_Tversky'
    split_seed : int, optional
        Seed of the random train/validation split only (default None: drawn from torch's global generator)
    patience : int, optional
        Early stopping: stop after this many epochs without a lower validation loss (default None: never)
    mixed_precision : bool
        Forward pass in float16 autocast with a gradient scaler, on CUDA only (default False). The loss is
        computed in float32.
    weight_decay : float
        Adam weight decay (default 0)
    grad_clip_norm : float, optional
        Clip the gradient norm to this value (default None: no clipping)
    scheduler_patience, scheduler_factor, scheduler_min_lr, scheduler_threshold, scheduler_cooldown
        Settings of the ReduceLROnPlateau learning-rate schedule (defaults 4, 0.1, 0, 1e-4, 0, as before)
    resume_from : str, optional
        Checkpoint to continue a run from (e.g. model_epoch_N.pt written with save_iter=True): restores weights,
        optimizer state, epoch counter, best loss and loss history, and continues at epoch N + 1. Unlike
        `load_weights`, which only starts a new run from the weights.
    reset_lr_on_resume : bool
        With resume_from: start again at `lr` instead of the learning rate stored in the checkpoint
    restore_scheduler_on_resume : bool
        With resume_from: also restore the learning-rate schedule's counters and the gradient scaler
    num_workers : int
        DataLoader worker processes (default 0)
    prefetch_factor : int
        Batches loaded ahead per worker, with num_workers > 0 (default 2)
    val_drop_last : bool
        True (default, as before): validation drops an incomplete last batch. False: every validation tile
        counts, the loss weighted per tile.
    kaiming_a : float
        Negative slope used for the He initialization gain (default 0, as before; 0.1 matches LeakyReLU(0.1))
    log : bool
        Write a per-epoch CSV log, a JSON summary and a plot of the training curves to save_dir
        (utils.training_logger.TrainingLogger; default False)
    status_file : bool
        Keep <save_name>_status.json in save_dir up to date during training (current epoch, batch, losses;
        replaced atomically, for monitoring a running job; default False)
    status_callback : callable, optional
        Called with the same status dict, e.g. by a GUI
    stop_requested : callable, optional
        Checked after every epoch; returning True ends training after that epoch
    cudnn_benchmark : bool, optional
        Set torch.backends.cudnn.benchmark for this run (default None: left as it is). Not with deterministic.
    """
    def __init__(self, dataset, num_epochs, network=Unet, batch_size=4, lr=1e-3, in_channels=1, out_channels=1,
                 channel_weights=None, n_filter=64, dilation=1, val_split=0.2, save_dir='./', save_name='model.pt',
                 save_iter=False, load_weights=False, loss_function='BCEDice', loss_params=(0.5, 0.5),
                 device: Union[torch.device, str] = 'auto', seed=None, deterministic=False, loss_kwargs=None,
                 split_seed=None, patience=None, mixed_precision=False, weight_decay=0.0, grad_clip_norm=None,
                 scheduler_patience=4, scheduler_factor=0.1, scheduler_min_lr=0.0, scheduler_threshold=1e-4,
                 scheduler_cooldown=0, resume_from=None, reset_lr_on_resume=False,
                 restore_scheduler_on_resume=False, num_workers=0, prefetch_factor=2, val_drop_last=True,
                 kaiming_a=0.0, log=False, status_file=False, status_callback=None, stop_requested=None,
                 cudnn_benchmark=None):

        if restore_scheduler_on_resume and reset_lr_on_resume:
            raise ValueError('restore_scheduler_on_resume and reset_lr_on_resume exclude each other: one '
                             'continues the old schedule, the other starts a new one')
        if deterministic and cudnn_benchmark:
            raise ValueError('deterministic=True needs cudnn_benchmark off')
        if save_iter not in (False, True, 'improved'):
            raise ValueError(f"save_iter must be False, True or 'improved', got {save_iter!r}")

        self.seed = seed
        self.deterministic = deterministic
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
            torch.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
        if deterministic:
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
            if hasattr(torch, 'use_deterministic_algorithms'):
                torch.use_deterministic_algorithms(True, warn_only=True)
            if torch.cuda.is_available() and os.environ.get('CUBLAS_WORKSPACE_CONFIG') not in (':4096:8', ':16:8'):
                warnings.warn(
                    "deterministic=True on CUDA requires the CUBLAS_WORKSPACE_CONFIG environment variable to be "
                    "set to ':4096:8' or ':16:8' before the process starts; it is not currently set, so CUDA "
                    "operations may still be nondeterministic.", RuntimeWarning)
        elif cudnn_benchmark is not None:
            torch.backends.cudnn.benchmark = bool(cudnn_benchmark)

        if device == 'auto':
            self.device = get_device()
        else:
            self.device = torch.device(device)

        # network: a class, a name, or 'auto' = the class of the checkpoint training starts from
        load_path = os.path.join(save_dir, save_name) if load_weights else None
        start_path = resume_from or load_path
        if network == 'auto':
            network = (network_from_state_dict(torch.load(start_path, map_location='cpu', weights_only=False)
                                               ['state_dict']) if start_path else Unet)
        elif isinstance(network, str):
            if network not in _NETWORKS:
                raise ValueError(f'network {network!r} unknown; one of {sorted(_NETWORKS)} or "auto"')
            network = _NETWORKS[network]
        self.network = network
        self.model = network(n_filter=n_filter, in_channels=in_channels, out_channels=out_channels,
                             dilation=dilation).to(self.device)
        self.model.apply(functools.partial(init_weights, a=kaiming_a) if kaiming_a else init_weights)
        self.data = dataset
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.best_loss = float('inf')
        self.save_iter = save_iter
        self.loss_function = loss_function
        self.loss_params = loss_params
        self.n_filter = n_filter
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.patience = patience
        self.grad_clip_norm = grad_clip_norm
        self.status_callback = status_callback
        self.stop_requested = stop_requested
        if channel_weights is None:
            self.channel_weights = torch.ones(out_channels)
        else:
            self.channel_weights = torch.tensor(channel_weights)

        # split training and validation data
        self.dim = dataset.dim_out
        held_out = getattr(dataset, 'val_indices', None)
        if held_out is not None:
            # validation tiles held out by the dataset before augmentation (DataProcess(holdout_val=True))
            val_set = set(held_out)
            train_data = Subset(dataset, [i for i in range(len(dataset)) if i not in val_set])
            val_data = Subset(dataset, list(held_out))
        else:
            num_val = int(len(dataset) * val_split)
            num_train = len(dataset) - num_val
            split_kwargs = {} if split_seed is None else {'generator': torch.Generator().manual_seed(split_seed)}
            train_data, val_data = random_split(dataset, [num_train, num_val], **split_kwargs)
        self._check_split_sizes(len(train_data), len(val_data), val_drop_last)

        loader_kwargs = {'batch_size': self.batch_size, 'pin_memory': True, 'num_workers': num_workers}
        if num_workers > 0:
            loader_kwargs['prefetch_factor'] = prefetch_factor
            # persistent workers keep their memory between epochs; known to leak on Windows
            loader_kwargs['persistent_workers'] = platform.system() != 'Windows'
        if self.seed is not None:
            generator = torch.Generator().manual_seed(self.seed)
            self.train_loader = DataLoader(train_data, drop_last=True, shuffle=True, generator=generator,
                                           **loader_kwargs)
        else:
            self.train_loader = DataLoader(train_data, drop_last=True, shuffle=True, **loader_kwargs)
        self.val_loader = DataLoader(val_data, drop_last=val_drop_last, **loader_kwargs)

        if loss_function not in LOSSES:
            raise ValueError(f'Loss "{loss_function}" not defined! One of {sorted(LOSSES)}')
        self.loss_kwargs = dict(loss_kwargs or {})
        self.criterion = LOSSES[loss_function](*loss_params, **self.loss_kwargs)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=weight_decay)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', patience=scheduler_patience, factor=scheduler_factor,
            min_lr=scheduler_min_lr, threshold=scheduler_threshold, cooldown=scheduler_cooldown)

        self.use_amp = bool(mixed_precision) and self.device.type == 'cuda'
        if mixed_precision and not self.use_amp:
            warnings.warn(f'mixed_precision=True is used on CUDA only; training on {self.device} in float32',
                          RuntimeWarning)
        self.scaler = _grad_scaler(self.use_amp)

        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.save_name = save_name
        stem = os.path.splitext(save_name)[0]
        self.status_path = os.path.join(save_dir, f'{stem}_status.json') if status_file else None
        self.params = {'optimizer': self.optimizer.state_dict(),
                       'lr': self.lr,
                       'loss_function': self.loss_function,
                       'loss_params': self.loss_params,
                       'loss_kwargs': self.loss_kwargs,
                       'n_filter': self.n_filter,
                       'dilation': dilation, 'batch_size': self.batch_size,
                       'augmentation': self.data.aug_factor,
                       'clip_threshold': self.data.clip_threshold,
                       'noise_lims': self.data.noise_lims,
                       'brightness_contrast': self.data.brightness_contrast,
                       'shiftscalerotate': self.data.shiftscalerotate,
                       'in_channels': in_channels, 'out_channels': out_channels,
                       'seed': self.seed,
                       'network': self.network.__name__,
                       # how the images were preprocessed; Predict applies the same CLAHE
                       'preprocess': {'clip_threshold': getattr(self.data, 'clip_threshold', None),
                                      'use_clahe': bool(getattr(self.data, 'use_clahe', False)),
                                      'clahe_kernel_size': getattr(self.data, 'clahe_kernel_size', None),
                                      'clahe_clip_limit': getattr(self.data, 'clahe_clip_limit', None)},
                       'holdout_val': held_out is not None}
        settings = {'split_seed': split_seed, 'patience': patience, 'mixed_precision': self.use_amp,
                    'weight_decay': weight_decay, 'grad_clip_norm': grad_clip_norm,
                    'scheduler_patience': scheduler_patience, 'scheduler_factor': scheduler_factor,
                    'scheduler_min_lr': scheduler_min_lr, 'scheduler_threshold': scheduler_threshold,
                    'scheduler_cooldown': scheduler_cooldown, 'val_drop_last': val_drop_last, 'kaiming_a': kaiming_a,
                    'deterministic': deterministic, 'n_train': len(train_data), 'n_val': len(val_data)}
        self.params['training_settings'] = settings
        if load_weights:
            self.state = torch.load(load_path, map_location=self.device, weights_only=False)
            self.model.load_state_dict(self.state['state_dict'])

        # resume a run: weights, optimizer, epoch counter, best loss, loss history
        self.start_epoch = 0
        self._train_history, self._val_history = [], []
        prior_time_s = 0.0
        if resume_from is not None:
            ckpt = torch.load(resume_from, map_location=self.device, weights_only=False)
            self.model.load_state_dict(ckpt['state_dict'])
            self.optimizer.load_state_dict(ckpt['optimizer'])
            self.start_epoch = int(ckpt['epoch']) + 1
            self.best_loss = float(ckpt['best_loss'])
            self._train_history = [float(v) for v in ckpt.get('train_loss', [])]
            self._val_history = [float(v) for v in ckpt.get('val_loss', [])]
            prior_time_s = float(ckpt.get('training_time_s') or 0.0)
            if reset_lr_on_resume:
                for group in self.optimizer.param_groups:
                    group['lr'] = self.lr
            if restore_scheduler_on_resume:
                if 'scheduler' in ckpt:
                    self.scheduler.load_state_dict(ckpt['scheduler'])
                else:
                    warnings.warn(f'{resume_from} holds no scheduler state; the schedule starts anew', RuntimeWarning)
                if ckpt.get('scaler') and self.use_amp:
                    self.scaler.load_state_dict(ckpt['scaler'])
            print(f'Resuming from {resume_from} at epoch {self.start_epoch} (best loss {self.best_loss:.5f})')

        self.logger = None
        if log:
            from ..utils.training_logger import TrainingLogger
            self.logger = TrainingLogger(save_dir, experiment_name=stem, resume=resume_from is not None,
                                         start_epoch=self.start_epoch if resume_from is not None else None,
                                         prior_time_s=prior_time_s if resume_from is not None else None)
            self.logger.set_metadata(network=self.network.__name__, batch_size=batch_size, lr=lr, n_filter=n_filter,
                                     num_epochs=num_epochs, loss_function=loss_function,
                                     loss_params=list(loss_params), loss_kwargs=self.loss_kwargs, seed=seed,
                                     **settings)
        self._prior_time_s = prior_time_s
        self._t0 = time.time()

    def _check_split_sizes(self, n_train, n_val, val_drop_last):
        if n_val == 0:
            raise ValueError(f'No validation tiles ({n_train} tiles in all): raise val_split or add training data')
        if n_train < self.batch_size:
            raise ValueError(f'Only {n_train} training tile(s), fewer than one batch (batch_size={self.batch_size})')
        if val_drop_last and n_val < self.batch_size:
            raise ValueError(f'Only {n_val} validation tile(s), fewer than one batch (batch_size={self.batch_size}): '
                             f'no validation batch. Use val_drop_last=False, a larger val_split or a smaller batch.')

    def _loss(self, y_logits, y_i):
        """Weighted mean over output channels of the loss of each channel, over the whole batch."""
        weights = self.channel_weights
        return sum(self.criterion(y_logits[:, ch], y_i[:, ch]) * weights[ch]
                   for ch in range(self.out_channels)) / sum(weights)

    def _elapsed_time_s(self):
        return self._prior_time_s + (time.time() - self._t0)

    def _write_status(self, **status):
        if self.status_path is None and self.status_callback is None:
            return
        status = {'timestamp': datetime.datetime.now().isoformat(timespec='seconds'),
                  'num_epochs': self.num_epochs, 'best_loss': self.best_loss, 'patience': self.patience, **status}
        if self.status_path is not None:
            tmp_path = self.status_path + '.tmp'
            try:
                with open(tmp_path, 'w') as f:
                    json.dump(status, f, indent=2)
                os.replace(tmp_path, self.status_path)
            except OSError as e:  # e.g. Windows refuses the rename while another program reads the file
                warnings.warn(f'status file not updated: {e}', RuntimeWarning)
        if self.status_callback is not None:
            self.status_callback(status)

    def __iterate(self, epoch, mode):
        """One pass over the training or validation data; returns the mean loss per tile."""
        train = mode == 'train'
        loader = self.train_loader if train else self.val_loader
        self.model.train(train)
        print(f'\nStarting {"training" if train else "validation"} epoch {epoch} ...')
        total, n_tiles = 0.0, 0
        report_every = max(1, len(loader) // 20)
        autocast = (torch.autocast('cuda', dtype=torch.float16) if self.use_amp else contextlib.nullcontext())
        with torch.set_grad_enabled(train):
            for i, batch_i in tqdm(enumerate(loader), total=len(loader), unit='batch'):
                x_i = batch_i['image'].view(-1, self.in_channels, self.dim[0], self.dim[1]).to(self.device)
                y_i = batch_i['mask'].view(-1, self.out_channels, self.dim[0], self.dim[1]).to(self.device)
                # Forward pass: Compute predicted y by passing x to the model
                with autocast:
                    y_pred, y_logits = self.model(x_i)
                loss = self._loss(y_logits.float(), y_i)

                if train:
                    # Zero gradients, perform a backward pass, and update the weights.
                    self.optimizer.zero_grad()
                    self.scaler.scale(loss).backward()  # scale() is a no-op when mixed precision is off
                    if self.grad_clip_norm is not None:
                        self.scaler.unscale_(self.optimizer)
                        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                    self.scaler.step(self.optimizer)
                    self.scaler.update()

                total += loss.item() * x_i.shape[0]
                n_tiles += x_i.shape[0]
                if (i + 1) % report_every == 0 or i + 1 == len(loader):
                    self._write_status(epoch=epoch, phase=mode, batch=i + 1, num_batches=len(loader),
                                       loss=total / n_tiles)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return total / n_tiles

    def start(self, test_data_path=None, result_path=None, test_resize_dim=(512, 512)):
        """
        Start network training. Optional: predict small test sample after each epoch.

        Parameters
        ----------
        test_data_path : str
            Path of folder with test tif files
        result_path : str
            Path for saving prediction results of test data
        test_resize_dim: tuple
            Resize dimensions for prediction of test movies

        Returns
        -------
        dict
            best_loss, the epochs trained, and the training and validation loss of every epoch
        """
        train_history, val_history = list(self._train_history), list(self._val_history)
        if val_history:
            epochs_no_improve = (self.start_epoch - 1) - int(np.argmin(val_history))
        else:
            epochs_no_improve = 0
        epoch = self.start_epoch - 1
        for epoch in range(self.start_epoch, self.num_epochs):
            t_epoch = time.time()
            train_loss = self.__iterate(epoch, 'train')
            with torch.no_grad():
                val_loss = self.__iterate(epoch, 'val')
            self.scheduler.step(val_loss)
            epoch_time = time.time() - t_epoch
            train_history.append(train_loss)
            val_history.append(val_loss)
            current_lr = self.optimizer.param_groups[0]['lr']
            if self.logger is not None:
                self.logger.log_epoch(epoch, train_loss, val_loss, current_lr, epoch_time)

            improved = val_loss < self.best_loss
            if improved:
                print('\nValidation loss improved from %s to %s - saving model state' % (
                    round(self.best_loss, 5), round(val_loss, 5)))
                self.best_loss = val_loss
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
            self.state = {
                'epoch': epoch,
                'best_loss': torch.tensor(self.best_loss),
                'state_dict': self.model.state_dict()}
            self.state.update(self.params)
            self.state.update({'optimizer': self.optimizer.state_dict(),
                               'scheduler': self.scheduler.state_dict(),
                               'scaler': self.scaler.state_dict() if self.use_amp else None,
                               'train_loss': list(train_history), 'val_loss': list(val_history),
                               'training_time_s': self._elapsed_time_s()})
            if improved:
                torch.save(self.state, self.save_dir + '/' + self.save_name)
            epoch_path = self.save_dir + '/' + f'model_epoch_{epoch}.pt'
            if self.save_iter == 'improved':
                if improved:
                    torch.save(self.state, epoch_path)
            elif self.save_iter:
                torch.save(self.state, epoch_path)
            self._write_status(epoch=epoch, phase='epoch_complete', loss=train_loss, val_loss=val_loss,
                               epoch_time_s=epoch_time, lr=current_lr, epochs_no_improve=epochs_no_improve)

            if test_data_path is not None:
                print('\nPredicting test data...')
                # this epoch's own weights when save_iter wrote them, else the best model so far
                model_path = epoch_path if os.path.isfile(epoch_path) else self.save_dir + '/' + self.save_name
                files = glob.glob(test_data_path + '*.tif')
                for i, file in enumerate(files):
                    img = tifffile.imread(file)
                    Predict(img, result_path + os.path.basename(file) + f'epoch_{epoch}.tif',
                            model_path, self.network, resize_dim=test_resize_dim,
                            invert=False, show_progress=False, device=self.device)

            if self.patience is not None and epochs_no_improve >= self.patience:
                print(f'\nEarly stopping: no improvement for {epochs_no_improve} epochs')
                break
            if self.stop_requested is not None and self.stop_requested():
                print('\nStop requested: training ends after this epoch')
                self._write_status(epoch=epoch, phase='stopped')
                break

        if self.logger is not None:
            self.logger.save_summary()
            self.logger.plot_training_curves(save=True, show=False)
        return {'best_loss': self.best_loss, 'last_epoch': epoch,
                'train_loss': train_history, 'val_loss': val_history}
