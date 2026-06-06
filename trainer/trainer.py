import os
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader
from sklearn.metrics import confusion_matrix

from losses import LogitAdjustedCELoss, BalancedSoftmaxLoss
from utils.visualization import plot_training_log, save_confusion_matrix


class Trainer:
    """
    Manages the full train / validate loop.

    Features
    --------
    * Mixed-precision training via ``torch.cuda.amp``.
    * Gradient clipping (max norm 1.0).
    * Logit-scale clamping to ``[0, log(100)]``.
    * Auxiliary losses for context and motion streams.
    * Saves best checkpoint and confusion matrix automatically.
    """

    AUX_WEIGHT = 0.3   # weight applied to each auxiliary loss

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler._LRScheduler,
        device: torch.device,
        save_dir: str,
        class_counts: List[int],
        class_names: List[str],
    ) -> None:
        self.model        = model
        self.train_loader = train_loader
        self.val_loader   = val_loader
        self.optimizer    = optimizer
        self.scheduler    = scheduler
        self.device       = device
        self.save_dir     = save_dir
        self.class_names  = class_names
        self.scaler       = GradScaler()

        self.criterion_main = LogitAdjustedCELoss(class_counts, tau=1.0).to(device)
        self.criterion_aux  = BalancedSoftmaxLoss(class_counts).to(device)

        self.history: Dict[str, List[float]] = {
            'train_uar': [], 'val_uar': [],
            'train_acc': [], 'val_acc': [],
            'train_loss': [], 'val_loss': [],
        }
        self.best_uar   = 0.0
        self.best_epoch = -1
        self.best_val: Tuple | None = None

        self._cm_path  = os.path.join(save_dir, 'best_confusion_matrix.png')
        self._log_path = os.path.join(save_dir, 'log.png')
        self._ckpt_path = os.path.join(save_dir, 'best_model.pth')

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------

    @staticmethod
    def _metrics_from_preds(targets: List[int], preds: List[int]) -> Tuple[float, float]:
        cm  = confusion_matrix(targets, preds)
        uar = float(np.nanmean(cm.diagonal() / (cm.sum(axis=1) + 1e-6)) * 100)
        acc = float(np.sum(cm.diagonal()) / (np.sum(cm) + 1e-6) * 100)
        return uar, acc

    # ------------------------------------------------------------------
    # One epoch
    # ------------------------------------------------------------------

    def _train_epoch(self) -> Tuple[float, float, float]:
        self.model.train()
        losses: List[float] = []
        all_preds, all_targets = [], []

        for i, (face_imgs, full_imgs, label) in enumerate(self.train_loader):
            face_imgs = face_imgs.to(self.device, non_blocking=True)
            full_imgs = full_imgs.to(self.device, non_blocking=True)
            label     = label.to(self.device, non_blocking=True)

            with autocast():
                output, aux_ctx, aux_mot = self.model(face_imgs, full_imgs, return_aux=True)
                loss = (
                    self.criterion_main(output, label)
                    + self.AUX_WEIGHT * self.criterion_aux(aux_ctx, label)
                    + self.AUX_WEIGHT * self.criterion_aux(aux_mot, label)
                )

            self.optimizer.zero_grad()
            self.scaler.scale(loss).backward()
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            self.scaler.step(self.optimizer)
            self.scaler.update()

            with torch.no_grad():
                self.model.logit_scale.clamp_(0, np.log(100))

            losses.append(loss.item())
            preds = torch.argmax(output, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(label.cpu().numpy())

            if i % 20 == 0:
                print(f'   Iter {i:04d}/{len(self.train_loader)} | loss {loss.item():.4f}')

        uar, acc = self._metrics_from_preds(all_targets, all_preds)
        return float(np.mean(losses)), uar, acc

    def _validate_epoch(self) -> Tuple[float, float, float, list, list]:
        self.model.eval()
        losses: List[float] = []
        all_preds, all_targets = [], []

        with torch.no_grad():
            for face_imgs, full_imgs, label in self.val_loader:
                face_imgs = face_imgs.to(self.device, non_blocking=True)
                full_imgs = full_imgs.to(self.device, non_blocking=True)
                label     = label.to(self.device, non_blocking=True)

                output = self.model(face_imgs, full_imgs)
                loss   = self.criterion_main(output, label)
                losses.append(loss.item())

                preds = torch.argmax(output, dim=1)
                all_preds.extend(preds.cpu().numpy())
                all_targets.extend(label.cpu().numpy())

        uar, acc = self._metrics_from_preds(all_targets, all_preds)
        return float(np.mean(losses)), uar, acc, all_targets, all_preds

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self, epochs: int) -> None:
        for epoch in range(epochs):
            print(f'\n=== Epoch {epoch + 1}/{epochs} ===')

            t_loss, t_uar, t_acc = self._train_epoch()
            v_loss, v_uar, v_acc, val_tgt, val_pred = self._validate_epoch()
            self.scheduler.step()

            self.history['train_loss'].append(t_loss)
            self.history['val_loss'].append(v_loss)
            self.history['train_uar'].append(t_uar)
            self.history['val_uar'].append(v_uar)
            self.history['train_acc'].append(t_acc)
            self.history['val_acc'].append(v_acc)

            print(f'Train | Loss {t_loss:.4f} | Acc {t_acc:.2f}% | UAR {t_uar:.2f}%')
            print(f'Valid | Loss {v_loss:.4f} | Acc {v_acc:.2f}% | UAR {v_uar:.2f}%')

            plot_training_log(self.history, self._log_path)

            if v_uar > self.best_uar:
                print(f'New best UAR: {self.best_uar:.2f}% -> {v_uar:.2f}%')
                self.best_uar   = v_uar
                self.best_epoch = epoch + 1
                self.best_val   = (v_loss, v_uar, v_acc)
                torch.save(self.model.state_dict(), self._ckpt_path)
                save_confusion_matrix(val_tgt, val_pred, self.class_names, self._cm_path)

        self._print_summary()

    def _print_summary(self) -> None:
        print('\n' + '=' * 60)
        print('TRAINING FINISHED')
        if self.best_val is not None:
            bl, bu, ba = self.best_val
            print(
                f'Best (epoch {self.best_epoch}) | '
                f'Loss {bl:.4f} | Acc {ba:.2f}% | UAR {bu:.2f}%'
            )
        print('=' * 60)
