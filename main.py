"""Entry point.

Two-phase training:
  phase1 (concept grounding, BCE)        -> output_dir/warmup/{last,old_best}.pth
  phase2 (hard-pair SupCon, CBL frozen)  -> output_dir/supcon/{last,old_best}.pth
"""

import copy
import os
import random
import logging
import argparse

import numpy as np
import torch
from timm.utils import NativeScaler

from data.load_data import load_data
from train_eval.attr_model import AttrViT
from train_eval.train_eval import make_bce, train_one_epoch, evaluate
from utils import create_scheduler, get_logger


def get_args():
    p = argparse.ArgumentParser("CLIP+CBL")
    p.add_argument("--data_set", default="cub")
    p.add_argument("--output_dir", default="exp/cub")
    p.add_argument("--seed", type=int, default=1028)
    p.add_argument("--device", default="cuda")
    p.add_argument("--phase1_epochs", type=int, default=50, help="Number of phase-1 BCE warmup epochs")
    p.add_argument("--phase2_epochs", type=int, default=10,
                   help="Number of phase-2 SupCon epochs (0 skips phase 2 and runs warmup only)")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--eval_batch_size", type=int, default=256, help="Feature-extraction batch size at eval time")
    p.add_argument("--num_workers", type=int, default=4)
    # Loss
    p.add_argument("--hard_top_k", type=int, default=16, help="Per anchor, number of most attribute-similar cross-class samples used as hard negatives")
    p.add_argument("--hard_pos_k", type=int, default=2, help="Hard positives: learn only the k least attribute-similar same-class images. 0 uses all positives.")
    p.add_argument("--tau_supcon", type=float, default=0.1, help="Contrastive temperature")
    p.add_argument("--eval_from_epoch", type=int, default=0, help="Start per-epoch evaluation from epoch N")
    p.add_argument("--ckpt", choices=["last", "old_best"], default="last",
                   help="Checkpoint used for phase 2 and the final result")
    # Inference
    p.add_argument("--ema", type=float, default=0.9, help="EMA momentum for new-class prototypes at inference")
    p.add_argument("--percentile", type=float, default=5.0, help="Percentile for LOO threshold calibration")
    p.add_argument("--tau_new_scale", type=float, default=0.8, help="New-class threshold = median(tau) * scale")
    # Optimizer
    p.add_argument("--features_lr", type=float, default=1e-4)
    p.add_argument("--cbl_lr", type=float, default=1e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    p.add_argument("--sched", default="cosine")
    p.add_argument("--min_lr", type=float, default=1e-5)
    p.add_argument("--warmup_lr", type=float, default=1e-4)
    p.add_argument("--warmup_epochs", type=int, default=5)
    p.add_argument("--cooldown_epochs", type=int, default=0)
    p.add_argument("--split_train_val", action="store_true",
                   help="Train on 80%% of the labelled support set and evaluate on the held-out 20%%")
    p.add_argument("--attr_npy", type=str, default=None,
                   help="Override path to the attribute matrix (.npy); a matching _meta.json must sit alongside it. Defaults to attrs_gen/out/matrix_label/{dataset}.npy")
    return p.parse_args()


def set_seed(seed):
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    np.random.seed(seed); random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _make_optim(args, model):
    """Build the optimizer, lr_scheduler, and loss_scaler.

    Called once per phase so that each phase gets an independent schedule.
    """
    optimizer = torch.optim.AdamW([
        {"params": [p for p in model.visual.parameters() if p.requires_grad], "lr": args.features_lr},
        {"params": model.cbl.parameters(), "lr": args.cbl_lr},
    ], weight_decay=args.weight_decay)
    lr_scheduler, _ = create_scheduler(args, optimizer)
    loss_scaler = NativeScaler()
    return optimizer, lr_scheduler, loss_scaler


def _train_phase(phase, n_epochs, args, model, _raw_model, optimizer, lr_scheduler,
                 loss_scaler, bce, support_loader, support_eval_loader, query_loader,
                 info, device, logger):
    set_seed(args.seed)
    disc_on = (phase == 2)
    cbl_frozen = (phase == 2)
    if phase == 2:
        for p in _raw_model.cbl.parameters():
            p.requires_grad_(False)

    best_old = -1.0
    last_path = os.path.join(args.output_dir, "last.pth")
    old_best_path = os.path.join(args.output_dir, "old_best.pth")

    def _eval(eval_model, tag):
        logger.info(f"  -- eval [{tag}] --")
        return evaluate(eval_model, support_eval_loader, query_loader, info, device,
                        ema=args.ema, percentile=args.percentile,
                        tau_new_scale=args.tau_new_scale, logger=logger)

    logger.info(f"Start phase{phase} training for {n_epochs} epochs")
    for epoch in range(n_epochs):
        tr = train_one_epoch(model, support_loader, optimizer, loss_scaler, bce,
                             epoch, args, device, logger,
                             disc_on=disc_on, cbl_frozen=cbl_frozen)
        lr_scheduler.step(epoch)
        logger.info(f"epoch {epoch}: bce {tr['loss_bce']:.4f} sup {tr['loss_sup']:.4f}")
        if epoch < args.eval_from_epoch and epoch != n_epochs - 1:
            continue
        res = _eval(model, f"epoch {epoch}")
        old_acc = res["strict"][1]
        if old_acc > best_old:
            best_old = old_acc
            torch.save({"model": _raw_model.state_dict(), "epoch": epoch, "res": res}, old_best_path)
            logger.info(f"  saved old_best (epoch {epoch}, old {old_acc:.4f})")
        if epoch == n_epochs - 1:
            torch.save({"model": _raw_model.state_dict(), "epoch": epoch, "res": res}, last_path)
            logger.info(f"  saved last (epoch {epoch})")

    return old_best_path if args.ckpt == "old_best" else last_path


def _report(path, phase, logger):
    ckpt = torch.load(path, map_location="cpu")
    s = ckpt["res"]["strict"]
    logger.info(f"Final phase{phase} [{os.path.basename(path)}, epoch {ckpt['epoch']}]: "
                f"All {s[0]:.4f} Old {s[1]:.4f} New {s[2]:.4f} #Cls {ckpt['res']['n_cls']}")
    return ckpt


def main():
    args = get_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    support_train, support_eval, query, info = load_data(args.data_set, attr_npy=args.attr_npy,
                                                         split_train_val=args.split_train_val)
    info["pos_weight"] = (info["n_fit"] - info["concept_counts"]).clamp(min=1) / info["concept_counts"].clamp(min=1)
    nk, N = info["n_known"], info["n_attr"]

    support_loader = torch.utils.data.DataLoader(
        support_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers,
        pin_memory=True, drop_last=False, persistent_workers=args.num_workers > 0)
    support_eval_loader = torch.utils.data.DataLoader(
        support_eval, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=False)
    query_loader = torch.utils.data.DataLoader(
        query, batch_size=args.eval_batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=True, persistent_workers=False)

    model = AttrViT(N, device=device).to(device)
    bce = make_bce(info["pos_weight"], device)
    _raw_model = model
    if torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(model)

    loaders = (support_loader, support_eval_loader, query_loader)
    p1_dir = os.path.join(args.output_dir, "warmup")
    os.makedirs(p1_dir, exist_ok=True)
    a1 = copy.copy(args)
    a1.output_dir = p1_dir
    a1.epochs = args.phase1_epochs
    logger1 = get_logger(level=logging.INFO, mode="w",
                         logger_fp=os.path.join(p1_dir, f"{args.data_set}.log"))
    logger1.info(f"args: {args}")
    logger1.info(f"support {len(support_train)} query {len(query)} n_known {nk} n_attr {N}")
    if args.split_train_val:
        logger1.info("[split_train_val] train on 80% of labelled images, evaluate on held-out 20%")
    logger1.info(f"random sampler: batch={args.batch_size} -> {len(support_loader)} batches/epoch")
    if torch.cuda.device_count() > 1:
        logger1.info(f"DataParallel: using {torch.cuda.device_count()} GPUs")
    opt1, sch1, scaler1 = _make_optim(a1, _raw_model)
    best_p1 = _train_phase(1, args.phase1_epochs, a1, model, _raw_model,
                           opt1, sch1, scaler1, bce, *loaders,
                           info, device, logger1)

    ckpt = _report(best_p1, 1, logger1)
    if args.phase2_epochs > 0:
        _raw_model.load_state_dict(ckpt["model"])

        p2_dir = os.path.join(args.output_dir, "supcon")
        os.makedirs(p2_dir, exist_ok=True)
        a2 = copy.copy(args)
        a2.output_dir = p2_dir
        a2.epochs = args.phase2_epochs
        logger2 = get_logger(level=logging.INFO, mode="w",
                             logger_fp=os.path.join(p2_dir, f"{args.data_set}.log"))

        opt2, sch2, scaler2 = _make_optim(a2, _raw_model)
        best_p2 = _train_phase(2, args.phase2_epochs, a2, model, _raw_model,
                               opt2, sch2, scaler2, bce, *loaders,
                               info, device, logger2)
        _report(best_p2, 2, logger2)


if __name__ == "__main__":
    main()
