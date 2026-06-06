"""
Entry point for training the tri-stream engagement recognition model.

Usage
-----
    python train.py

Override config values via environment variables or edit config.py directly.
"""

import gc
import os

import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import clip

from config import Config
from datasets import RawTriStreamDataset
from models import Direct_Motion_TriStream_Text_Model
from trainer import Trainer
from utils import setup_seed


def build_dataloaders(cfg: Config, preprocess):
    train_ds = RawTriStreamDataset(cfg.train_list, cfg.root_dir, cfg.num_segments, transform=preprocess)
    val_ds   = RawTriStreamDataset(cfg.test_list,  cfg.root_dir, cfg.num_segments, transform=preprocess)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.workers, pin_memory=True, drop_last=True,
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False,
        num_workers=cfg.workers, pin_memory=True,
    )
    return train_loader, val_loader


def build_optimizer(model: torch.nn.Module, cfg: Config):
    head_params, prompt_params, logit_params = [], [], []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if 'prompt_learner' in name:
            prompt_params.append(param)
        elif 'logit_scale' in name:
            logit_params.append(param)
        else:
            head_params.append(param)

    print(
        f'Trainable params — head: {len(head_params)} | '
        f'prompts: {len(prompt_params)} | logit: {len(logit_params)}'
    )

    return optim.AdamW(
        [
            {'params': head_params,   'lr': cfg.lr_head},
            {'params': prompt_params, 'lr': cfg.lr_prompt},
            {'params': logit_params,  'lr': cfg.lr_logit()},
        ],
        weight_decay=cfg.weight_decay,
    )


def main():
    cfg = Config()
    os.makedirs(cfg.output_dir, exist_ok=True)

    device = setup_seed(cfg.seed, cfg.gpu)
    print(f'Device: {device}')

    print('Loading CLIP backbone …')
    clip_model, preprocess = clip.load(cfg.backbone_name, device='cpu')

    print('Building data loaders …')
    train_loader, val_loader = build_dataloaders(cfg, preprocess)

    print('Building model …')
    model = Direct_Motion_TriStream_Text_Model(
        clip_model        = clip_model,
        class_descriptors = cfg.class_descriptors,
        hidden_dim        = cfg.hidden_dim,
        num_segments      = cfg.num_segments,
        n_ctx             = cfg.n_ctx,
        ctx_init          = cfg.ctx_init,
    ).to(device)

    optimizer = build_optimizer(model, cfg)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    trainer = Trainer(
        model        = model,
        train_loader = train_loader,
        val_loader   = val_loader,
        optimizer    = optimizer,
        scheduler    = scheduler,
        device       = device,
        save_dir     = cfg.output_dir,
        class_counts = cfg.class_counts,
        class_names  = cfg.class_names,
    )
    trainer.run(cfg.epochs)


if __name__ == '__main__':
    gc.collect()
    torch.cuda.empty_cache()
    main()
