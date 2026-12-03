import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from utils import split_cluster_acc_v1, split_cluster_acc_v2


# ----------------------------- Loss ----------------------------- #

def make_bce(pos_weight, device):
    """BCEWithLogitsLoss. pos_weight[N] is the per-column positive/negative balance (per column, scales the positive term only)."""
    return nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))


def supcon_hard(a, attr, targets, tau=0.1, topk=16, hard_pos_k=0):
    with torch.autocast(device_type=a.device.type, enabled=False):
        a_n = F.normalize(a.float(), dim=1)
        B = a.size(0)
        sim = (a_n @ a_n.t()) / tau
        self_mask = torch.eye(B, dtype=torch.bool, device=a.device)
        same = targets.unsqueeze(0) == targets.unsqueeze(1)
        pos = same & ~self_mask
        diff = ~same

        attr_n = F.normalize(attr.float(), dim=1)
        attr_sim = attr_n @ attr_n.t()

        k = min(topk, B - 1)
        _, topi = attr_sim.masked_fill(~diff, -1.0).topk(k, dim=1)
        hardneg = torch.zeros(B, B, dtype=torch.bool, device=a.device)
        hardneg.scatter_(1, topi, True)
        hardneg &= diff

        if hard_pos_k > 0:
            kp = min(hard_pos_k, B - 1)
            _, loi = attr_sim.masked_fill(~pos, 2.0).topk(kp, dim=1, largest=False)
            num_set = torch.zeros(B, B, dtype=torch.bool, device=a.device)
            num_set.scatter_(1, loi, True)
            num_set &= pos
        else:
            num_set = pos

        cand = num_set | hardneg
        denom = torch.logsumexp(sim.masked_fill(~cand, float("-inf")), dim=1)
        log_prob = sim - denom.unsqueeze(1)
        pos_log = (log_prob * num_set).sum(1) / num_set.sum(1).clamp(min=1)
        valid = (num_set.sum(1) > 0) & (hardneg.sum(1) > 0)
        return -(pos_log[valid]).mean() if valid.any() else a.new_zeros(())


def train_one_epoch(model, loader, optimizer, loss_scaler, bce, epoch, args, device, logger,
                    *, disc_on=False, cbl_frozen=False):
    model.train()
    agg = {"bce": 0.0, "sup": 0.0, "n": 0}
    for img, attr_row, target, _ in loader:
        img = img.to(device, non_blocking=True)
        attr_row = attr_row.to(device, non_blocking=True)
        target = target.to(device, non_blocking=True)

        with torch.cuda.amp.autocast():
            logit = model(img)
            a = torch.sigmoid(logit)
            loss_bce = bce(logit, attr_row)
            loss = logit.new_zeros(()) if cbl_frozen else loss_bce
            loss_sup = logit.new_zeros(())
            if disc_on:
                loss_sup = supcon_hard(a, attr_row, target,
                                       tau=args.tau_supcon, topk=args.hard_top_k,
                                       hard_pos_k=args.hard_pos_k)
                loss = loss + loss_sup

        optimizer.zero_grad()
        loss_scaler(loss, optimizer, parameters=model.parameters())

        bs = img.size(0)
        agg["bce"] += loss_bce.item() * bs
        agg["sup"] += float(loss_sup.detach()) * bs
        agg["n"] += bs
    n = agg["n"]
    return {"loss_bce": agg["bce"] / n, "loss_sup": agg["sup"] / n,
            "disc_on": disc_on, "cbl_frozen": cbl_frozen}

@torch.no_grad()
def extract(model, loader, device):
    model.eval()
    A, T, K = [], [], []
    for img, target, key in tqdm(loader, leave=False, desc="extract"):
        with torch.cuda.amp.autocast():
            a = torch.sigmoid(model(img.to(device)))
        A.append(F.normalize(a.float(), dim=1).cpu())
        T.append(target); K.append(key)
    return torch.cat(A).numpy().astype(np.float32), torch.cat(T).numpy(), torch.cat(K).numpy()


def build_known_single(a_sup, sup_labels, n_known):
    """Single prototype = L2-normalized mean of each class's support activations. Returns [nk,N] float64."""
    N = a_sup.shape[1]
    P = np.zeros((n_known, N), dtype=np.float64)
    for c in range(n_known):
        Xc = a_sup[sup_labels == c]
        if len(Xc):
            P[c] = Xc.mean(0)
    return P / (np.linalg.norm(P, axis=1, keepdims=True) + 1e-8)


def estimate_thresholds_loo(a_sup, sup_labels, n_known, percentile):
    tau = np.zeros(n_known, dtype=np.float64)
    for c in range(n_known):
        Xc = a_sup[sup_labels == c]                    # [n_c,N], already L2-normalized
        n_c = len(Xc)
        if n_c == 0:
            tau[c] = -1.0; continue
        if n_c == 1:
            tau[c] = 1.0; continue                     # degenerate: the sole sample is the prototype
        sum_c = Xc.sum(0)                              # [N]
        loo_mean = (sum_c[None, :] - Xc) / (n_c - 1)   # [n_c,N] each sample's LOO centroid
        loo_proto = loo_mean / (np.linalg.norm(loo_mean, axis=1, keepdims=True) + 1e-8)
        cos = (Xc * loo_proto).sum(1)                  # [n_c] each sample's cosine to its LOO prototype
        tau[c] = np.percentile(cos, percentile)
    return tau


def online_inference(a_q, P_known, tau, tau_new, ema=0.9, n_known=None):
    Q, N = a_q.shape
    nk = P_known.shape[0] if n_known is None else n_known
    Sk = a_q @ P_known.T                               # [Q,nk] known prototypes frozen, scored for the whole batch
    new_P = np.zeros((Q, N), dtype=np.float64)
    n_new = 0
    preds = np.empty(Q, dtype=np.int64)

    for i in range(Q):
        a_i = a_q[i]
        s_known = Sk[i]
        if n_new:
            s_new = new_P[:n_new] @ a_i
            S_all = np.concatenate([s_known, s_new])
            tau_all = np.concatenate([tau, np.full(n_new, tau_new)])
        else:
            S_all, tau_all = s_known, tau
        passing = S_all >= tau_all
        if passing.any():
            best = int(np.where(passing, S_all, -1e9).argmax())     # among those above threshold, take the highest raw cosine
            if best >= nk:                              # matched a new class -> EMA absorption
                k = best - nk
                preds[i] = nk + k
                p = ema * new_P[k] + (1 - ema) * a_i
                new_P[k] = p / (np.linalg.norm(p) + 1e-8)
            else:                                       # matched a known-class prototype
                preds[i] = best
        else:                                           # none above threshold -> open a new class
            new_P[n_new] = a_i
            preds[i] = nk + n_new
            n_new += 1
    return preds, n_new


def evaluate(model, sup_loader, q_loader, info, device,
             ema=0.9, percentile=5.0, tau_new_scale=0.7, logger=None):
    nk = info["n_known"]
    a_sup, sup_labels, _ = extract(model, sup_loader, device)
    a_q, targets, _ = extract(model, q_loader, device)

    # Single prototype: L2-normalized mean of each class's support activations + LOO threshold calibration.
    P_known = build_known_single(a_sup, sup_labels, nk)
    tau = estimate_thresholds_loo(a_sup, sup_labels, nk, percentile)
    tau_new = float(np.median(tau)) * tau_new_scale
    preds, n_new = online_inference(a_q, P_known, tau, tau_new, ema, n_known=nk)

    mask = targets < nk
    g = split_cluster_acc_v1(targets, preds, mask) if 0 < mask.sum() < len(mask) else None
    s = split_cluster_acc_v2(targets, preds, mask)
    n_cls = int(len(np.unique(preds)))
    if logger:
        logger.info(f"  Strict all {s[0]:.4f} old {s[1]:.4f} new {s[2]:.4f} | n_new {n_new}  #Cls {n_cls}")
    return {"greedy": g, "strict": s, "n_cls": n_cls, "n_new": int(n_new)}
