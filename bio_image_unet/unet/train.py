import glob
import os
import random
import warnings
from typing import Union

import numpy as np
import tifffile
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from tqdm import tqdm

from .losses import (BCEDiceLoss, BCE_TverskyLoss, ClampedFocalTverskyLoss, FocalTverskyLoss, TverskyLoss,
                     logcoshTverskyLoss)
from .predict import Predict
from .unet import Unet
from ..utils import init_weights, get_device

# loss_function names -> classes; loss_params are passed positionally, loss_kwargs by name
LOSSES = {'BCEDice': BCEDiceLoss, 'Tversky': TverskyLoss, 'logcoshTversky': logcoshTverskyLoss,
          'FocalTversky': FocalTverskyLoss, 'ClampedFocalTversky': ClampedFocalTverskyLoss,
          'BCE_Tversky': BCE_TverskyLoss}


class Trainer:
    """
    Class for training of neural network. Creates trainer object, training is started with .start().

    Parameters
    ----------
    dataset
        Training data, object of PyTorch Dataset class
    num_epochs : int
        Number of training epochs
    network
        Network class (Default Unet)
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
        Validation split
    save_dir : str
        Path of directory to save trained networks
    save_name : str
        Base name for saving trained networks
    save_iter : bool
        If True, network state is save after each epoch
    load_weights : str, optional
        If not None, network state is loaded before training
    loss_function : str
        Loss function ('BCEDice', 'Tversky', 'logcoshTversky', 'FocalTversky', 'ClampedFocalTversky' or
        'BCE_Tversky'; see losses.py)
    loss_params : tuple
        Positional parameters of the loss function, depends on chosen loss function
    loss_kwargs : dict, optional
        Keyword parameters of the loss function, e.g. {'corrected_smooth': True} for 'BCEDice' or
        {'pos_weight': 20, 'svls_sigma': 1.0} for 'BCE_Tversky'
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
    """
    def __init__(self, dataset, num_epochs, network=Unet, batch_size=4, lr=1e-3, in_channels=1, out_channels=1,
                 channel_weights=None, n_filter=64, dilation=1, val_split=0.2, save_dir='./', save_name='model.pt',
                 save_iter=False, load_weights=False, loss_function='BCEDice', loss_params=(0.5, 0.5),
                 device: Union[torch.device, str] = 'auto', seed=None, deterministic=False, loss_kwargs=None):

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

        if device == 'auto':
            self.device = get_device()
        else:
            self.device = torch.device(device)
        self.network = network
        self.model = network(n_filter=n_filter, in_channels=in_channels, out_channels=out_channels,
                             dilation=dilation).to(self.device)
        self.model.apply(init_weights)
        self.data = dataset
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.lr = lr
        self.best_loss = torch.tensor(float('inf'))
        self.save_iter = save_iter
        self.loss_function = loss_function
        self.loss_params = loss_params
        self.n_filter = n_filter
        self.in_channels = in_channels
        self.out_channels = out_channels
        if channel_weights is None:
            self.channel_weights = torch.ones(out_channels)
        else:
            self.channel_weights = torch.tensor(channel_weights)

        # split training and validation data
        num_val = int(len(dataset) * val_split)
        num_train = len(dataset) - num_val
        self.dim = dataset.dim_out
        train_data, val_data = random_split(dataset, [num_train, num_val])
        if self.seed is not None:
            generator = torch.Generator().manual_seed(self.seed)
            self.train_loader = DataLoader(train_data, batch_size=self.batch_size, pin_memory=True, drop_last=True,
                                           shuffle=True, generator=generator)
        else:
            self.train_loader = DataLoader(train_data, batch_size=self.batch_size, pin_memory=True, drop_last=True)
        self.val_loader = DataLoader(val_data, batch_size=self.batch_size, pin_memory=True, drop_last=True)
        if loss_function not in LOSSES:
            raise ValueError(f'Loss "{loss_function}" not defined! One of {sorted(LOSSES)}')
        self.loss_kwargs = dict(loss_kwargs or {})
        self.criterion = LOSSES[loss_function](*loss_params, **self.loss_kwargs)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(self.optimizer, mode='min', patience=4, factor=0.1)
        self.save_dir = save_dir
        os.makedirs(self.save_dir, exist_ok=True)
        self.save_name = save_name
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
                       'seed': self.seed}
        if load_weights:
            self.state = torch.load(self.save_dir + '/' + self.save_name)
            self.model.load_state_dict(self.state['state_dict'])

    def _loss(self, y_logits, y_i):
        """Weighted mean over output channels of the loss of each channel, over the whole batch."""
        weights = self.channel_weights
        return sum(self.criterion(y_logits[:, ch], y_i[:, ch]) * weights[ch]
                   for ch in range(self.out_channels)) / sum(weights)

    def __iterate(self, epoch, mode):
        if mode == 'train':
            self.model.train()
            print('\nStarting training epoch %s ...' % epoch)
            for i, batch_i in tqdm(enumerate(self.train_loader), total=len(self.train_loader), unit='batch'):
                x_i = batch_i['image'].view(self.batch_size, self.in_channels, self.dim[0], self.dim[1]).to(self.device)
                y_i = batch_i['mask'].view(self.batch_size, self.out_channels, self.dim[0], self.dim[1]).to(self.device)
                # Forward pass: Compute predicted y by passing x to the model
                y_pred, y_logits = self.model(x_i)

                # Compute loss
                loss = self._loss(y_logits, y_i)

                # Zero gradients, perform a backward pass, and update the weights.
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()

        elif mode == 'val':
            self.model.eval()
            loss_list = []
            print('\nStarting validation epoch %s ...' % epoch)
            with torch.no_grad():
                for i, batch_i in tqdm(enumerate(self.val_loader), total=len(self.val_loader), unit='batch'):
                    x_i = batch_i['image'].view(self.batch_size, self.in_channels, self.dim[0], self.dim[1]).to(self.device)
                    y_i = batch_i['mask'].view(self.batch_size, self.out_channels, self.dim[0], self.dim[1]).to(self.device)
                    # Forward pass: Compute predicted y by passing x to the model
                    y_pred, y_logits = self.model(x_i)
                    # Compute loss
                    loss = self._loss(y_logits, y_i)
                    loss_list.append(loss.detach())
            val_loss = torch.stack(loss_list).mean()
            return val_loss

        torch.cuda.empty_cache()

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
        """
        for epoch in range(self.num_epochs):
            self.__iterate(epoch, 'train')
            self.state = {
                'epoch': epoch,
                'best_loss': self.best_loss,
                'state_dict': self.model.state_dict()}
            self.state.update(self.params)
            with torch.no_grad():
                val_loss = self.__iterate(epoch, 'val')
                self.scheduler.step(val_loss)
            if val_loss < self.best_loss:
                print('\nValidation loss improved from %s to %s - saving model state' % (
                    round(self.best_loss.item(), 5), round(val_loss.item(), 5)))
                self.state['best_loss'] = self.best_loss = val_loss
                torch.save(self.state, self.save_dir + '/' + self.save_name)
            if self.save_iter:
                torch.save(self.state, self.save_dir + '/' + f'model_epoch_{epoch}.pt')

            if test_data_path is not None:
                print('\nPredicting test data...')
                # this epoch's own weights when save_iter wrote them, else the best model so far
                model_path = self.save_dir + '/' + (f'model_epoch_{epoch}.pt' if self.save_iter else self.save_name)
                files = glob.glob(test_data_path + '*.tif')
                for i, file in enumerate(files):
                    img = tifffile.imread(file)
                    Predict(img, result_path + os.path.basename(file) + f'epoch_{epoch}.tif',
                            model_path, self.network, resize_dim=test_resize_dim,
                            invert=False, show_progress=False)

