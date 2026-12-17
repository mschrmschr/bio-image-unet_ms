"""
Per-epoch training log: CSV (loss, learning rate, epoch time, peak GPU memory), a JSON summary and a
4-panel plot of the training curves.
"""
import csv
import json
import os
import time
from datetime import datetime

import matplotlib as mpl
import numpy as np
import torch
from matplotlib.figure import Figure  # no pyplot: no GUI backend needed, safe in threads and subprocesses


class TrainingLogger:
    """
    Training log written next to the checkpoints.

    Files: <experiment_name>_log.csv (one row per epoch), <experiment_name>_summary.json and
    <experiment_name>_curves.png.

    Usage::

        logger = TrainingLogger(save_dir='./logs', experiment_name='run1')
        logger.log_epoch(epoch, train_loss, val_loss, lr, epoch_time)   # in the training loop
        logger.save_summary(); logger.plot_training_curves()            # at the end

    Parameters
    ----------
    save_dir : str
        Directory for the log files
    experiment_name : str, optional
        Base name of the files (default: training_<timestamp>)
    resume : bool, optional
        If True and the CSV of an earlier run exists, its rows are loaded and new rows appended to it.
    start_epoch : int, optional
        With resume: the epoch the run continues at. Rows of this epoch and later (they are trained again)
        are dropped from the CSV, and an epoch logged twice keeps its last row.
    prior_time_s : float, optional
        With resume: training time of the earlier sessions in seconds. None = the sum of the kept rows'
        epoch times.
    """

    def __init__(self, save_dir, experiment_name=None, resume=False, start_epoch=None, prior_time_s=None):
        self.save_dir = save_dir
        os.makedirs(save_dir, exist_ok=True)
        if experiment_name is None:
            experiment_name = f"training_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.experiment_name = experiment_name

        self.log_csv = os.path.join(save_dir, f'{experiment_name}_log.csv')
        self.summary_json = os.path.join(save_dir, f'{experiment_name}_summary.json')
        self.plot_path = os.path.join(save_dir, f'{experiment_name}_curves.png')

        self.epochs, self.train_losses, self.val_losses = [], [], []
        self.learning_rates, self.epoch_times, self.gpu_memory_mb = [], [], []
        self.best_epoch = None
        self.best_val_loss = float('inf')
        self.start_time = time.time()
        self.prior_time_s = 0.0
        self.metadata = {}

        if resume and os.path.isfile(self.log_csv):
            self._load_existing_csv(start_epoch)
        else:
            self._init_csv()
        if resume:
            self.prior_time_s = float(prior_time_s) if prior_time_s is not None else float(sum(self.epoch_times))
        self._reset_peak_memory()

    def _init_csv(self):
        with open(self.log_csv, 'w', newline='') as f:
            csv.writer(f).writerow(['epoch', 'train_loss', 'val_loss', 'learning_rate', 'epoch_time_s',
                                    'gpu_memory_mb', 'is_best'])

    def _load_existing_csv(self, start_epoch=None):
        with open(self.log_csv, 'r', newline='') as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            rows = list(reader)
        if start_epoch is not None:
            by_epoch = {int(row['epoch']): row for row in rows}
            kept = [by_epoch[e] for e in sorted(by_epoch) if e < start_epoch]
            if kept != rows:
                tmp_path = self.log_csv + '.tmp'
                with open(tmp_path, 'w', newline='') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(kept)
                os.replace(tmp_path, self.log_csv)
            rows = kept
        for row in rows:
            self.epochs.append(int(row['epoch']))
            self.train_losses.append(float(row['train_loss']))
            self.val_losses.append(float(row['val_loss']))
            self.learning_rates.append(float(row['learning_rate']))
            self.epoch_times.append(float(row['epoch_time_s']))
            self.gpu_memory_mb.append(float(row['gpu_memory_mb']))
        if self.val_losses:
            best_idx = int(np.argmin(self.val_losses))
            self.best_epoch = self.epochs[best_idx]
            self.best_val_loss = self.val_losses[best_idx]

    @staticmethod
    def _reset_peak_memory():
        """Start a new GPU peak-memory window, so each epoch records its own peak."""
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()

    def elapsed_time_s(self):
        """Training time so far in seconds, including earlier sessions of a resumed run."""
        return self.prior_time_s + (time.time() - self.start_time)

    def set_metadata(self, **kwargs):
        """Hyperparameters and other settings, written into the summary."""
        self.metadata.update(kwargs)

    def log_epoch(self, epoch, train_loss, val_loss, lr, epoch_time):
        """Append one epoch to the log."""
        train_loss, val_loss = float(train_loss), float(val_loss)
        self.epochs.append(epoch)
        self.train_losses.append(train_loss)
        self.val_losses.append(val_loss)
        self.learning_rates.append(lr)
        self.epoch_times.append(epoch_time)
        if torch.cuda.is_available() and torch.cuda.is_initialized():
            self.gpu_memory_mb.append(torch.cuda.max_memory_allocated() / 1024 ** 2)
            self._reset_peak_memory()
        else:
            self.gpu_memory_mb.append(0.0)
        is_best = val_loss < self.best_val_loss
        if is_best:
            self.best_epoch, self.best_val_loss = epoch, val_loss
        with open(self.log_csv, 'a', newline='') as f:
            csv.writer(f).writerow([epoch, f'{train_loss:.6f}', f'{val_loss:.6f}', f'{lr:.8f}', f'{epoch_time:.2f}',
                                    f'{self.gpu_memory_mb[-1]:.1f}', is_best])

    def save_summary(self):
        """Write and return the JSON summary."""
        summary = {
            'experiment_name': self.experiment_name,
            'date': datetime.now().isoformat(),
            'total_epochs': len(self.epochs),
            'total_time_hours': self.elapsed_time_s() / 3600,
            'avg_epoch_time_s': float(np.mean(self.epoch_times)) if self.epoch_times else 0.0,
            'best_epoch': self.best_epoch,
            'best_val_loss': float(self.best_val_loss),
            'final_train_loss': self.train_losses[-1] if self.train_losses else None,
            'final_val_loss': self.val_losses[-1] if self.val_losses else None,
            'metadata': self.metadata,
            'gpu_memory_peak_mb': max(self.gpu_memory_mb) if self.gpu_memory_mb else 0.0,
        }
        with open(self.summary_json, 'w') as f:
            json.dump(summary, f, indent=2, default=str)
        return summary

    def plot_training_curves(self, save=True, show=False):
        """4-panel figure: losses, learning rate, epoch time, peak GPU memory. Returns the figure."""
        if not self.epochs:
            return None
        if show:
            import matplotlib.pyplot as plt
            fig = plt.figure(figsize=(14, 10))
        else:
            fig = Figure(figsize=(14, 10))
        axes = fig.subplots(2, 2)
        fig.suptitle(f'Training: {self.experiment_name}', fontsize=14)

        ax = axes[0, 0]
        ax.plot(self.epochs, self.train_losses, label='training')
        ax.plot(self.epochs, self.val_losses, label='validation')
        if self.best_epoch is not None:
            ax.axvline(self.best_epoch, color='grey', linestyle='--', label=f'best (epoch {self.best_epoch})')
        ax.set(xlabel='Epoch', ylabel='Loss', title='Loss')
        ax.legend(loc='best')

        ax = axes[0, 1]
        ax.plot(self.epochs, self.learning_rates)
        ax.set(xlabel='Epoch', ylabel='Learning rate', title='Learning rate', yscale='log')

        ax = axes[1, 0]
        ax.plot(self.epochs, self.epoch_times)
        ax.set(xlabel='Epoch', ylabel='Time (s)', title='Time per epoch')

        ax = axes[1, 1]
        if self.gpu_memory_mb and max(self.gpu_memory_mb) > 0:
            ax.plot(self.epochs, self.gpu_memory_mb)
            ax.set(ylabel='Peak memory (MB)')
        else:
            ax.text(0.5, 0.5, 'no GPU', ha='center', va='center')
        ax.set(xlabel='Epoch', title='Peak GPU memory')

        for a in axes.flat:
            a.grid(True, alpha=0.3)
        fig.tight_layout()
        if save:
            fig.savefig(self.plot_path, dpi=150, bbox_inches='tight')
        if show:
            plt.show()
        return fig


def compare_training_runs(log_dirs, names=None):
    """Training and validation loss of several runs (folders holding a *_log.csv) side by side; returns the figure."""
    names = names or [f'Run {i + 1}' for i in range(len(log_dirs))]
    fig = Figure(figsize=(14, 5))
    axes = fig.subplots(1, 2)
    colors = mpl.colormaps['tab10'](np.linspace(0, 1, max(len(log_dirs), 1)))
    for log_dir, name, color in zip(log_dirs, names, colors):
        csv_files = sorted(f for f in os.listdir(log_dir) if f.endswith('_log.csv'))
        if not csv_files:
            continue
        data = np.genfromtxt(os.path.join(log_dir, csv_files[0]), delimiter=',', skip_header=1, ndmin=2)
        axes[0].plot(data[:, 0], data[:, 1], color=color, label=name)
        axes[1].plot(data[:, 0], data[:, 2], color=color, label=name)
    for ax, title in zip(axes, ('Training loss', 'Validation loss')):
        ax.set(xlabel='Epoch', ylabel='Loss', title=title)
        ax.legend()
        ax.grid(True, alpha=0.3)
    fig.tight_layout()
    return fig
