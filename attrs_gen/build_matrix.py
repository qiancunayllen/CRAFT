import argparse
import json
import os

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def vlm_raw_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "vlm_raw", f"{dataset}.jsonl")


def global_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step2_global", f"{dataset}.json")


def matrix_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "matrix_label", f"{dataset}.npy")


def meta_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "matrix_label", f"{dataset}_meta.json")


def _iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                yield json.loads(line)


def _load_inputs(dataset):
    vlm_p, glob_p = vlm_raw_path(dataset), global_path(dataset)
    if not os.path.exists(vlm_p):
        raise FileNotFoundError(f"VLM raw not found: {vlm_p}")
    if not os.path.exists(glob_p):
        raise FileNotFoundError(f"Global attribute table V not found: {glob_p} (run step2 apply first)")

    images = {}
    for r in _iter_jsonl(vlm_p):
        images[int(r["uq_idx"])] = r
    row_uq = sorted(images)
    row_of = {uq: i for i, uq in enumerate(row_uq)}

    labels = np.array([images[uq].get("class_id") for uq in row_uq])
    n_c = {}
    for uq in row_uq:
        n_c[images[uq].get("class_id")] = n_c.get(images[uq].get("class_id"), 0) + 1

    V = json.load(open(glob_p, encoding="utf-8"))
    attrs = sorted(V["attributes"], key=lambda a: a["canonical_id"])
    return images, row_uq, row_of, labels, n_c, attrs


def _build_matrix(attrs, n_img, row_of, n_c, tau=0.0):
    kept_idx, kept_uq = [], []
    for j, a in enumerate(attrs):
        uq_lists = [sc["uq_idx"] for sc in a["source_classes"]
                    if n_c.get(sc["class_id"], 0) and len(sc["uq_idx"]) / n_c[sc["class_id"]] >= tau]
        if uq_lists:
            kept_idx.append(j)
            kept_uq.append(uq_lists)

    M = np.zeros((n_img, len(kept_idx)), dtype=np.uint8)
    missing = 0
    for col, uq_lists in enumerate(kept_uq):
        for uq_list in uq_lists:
            idx = [row_of[int(u)] for u in uq_list if int(u) in row_of]
            missing += len(uq_list) - len(idx)
            M[idx, col] = 1
    return M, kept_idx, missing


def _ncm_accuracy(M, labels):
    if M.shape[1] == 0:
        return 0.0
    classes = np.unique(labels)
    cents = np.stack([M[labels == c].mean(0) for c in classes]).astype(np.float32)
    bias = 0.5 * (cents ** 2).sum(1)
    correct = 0
    for s in range(0, M.shape[0], 4096):
        sc = M[s:s + 4096].astype(np.float32) @ cents.T - bias
        correct += int((classes[sc.argmax(1)] == labels[s:s + 4096]).sum())
    return correct / M.shape[0]


def resolve_output_paths(dataset, output=None):
    if output is None:
        return matrix_path(dataset), meta_path(dataset)
    stem = output[:-4] if output.endswith(".npy") else output
    return stem + ".npy", stem + "_meta.json"


def run(dataset, tau=0.0, min_df=0, output=None):
    images, row_uq, row_of, labels, n_c, attrs = _load_inputs(dataset)
    n_img = len(row_uq)
    M, kept_idx, missing = _build_matrix(attrs, n_img, row_of, n_c, tau)

    dropped_df = 0
    if min_df > 0 and M.shape[1]:
        keep = M.sum(0) >= min_df
        dropped_df = int((~keep).sum())
        M = M[:, keep]
        kept_idx = [j for j, k in zip(kept_idx, keep) if k]

    n_attr = M.shape[1]

    out_npy, out_meta = resolve_output_paths(dataset, output)
    os.makedirs(os.path.dirname(out_npy), exist_ok=True)
    np.save(out_npy, M)

    rows_meta = [{
        "row": row_of[uq], "uq_idx": uq,
        "class_id": images[uq].get("class_id"), "class_name": images[uq].get("class_name"),
        "filepath": images[uq].get("filepath"),
    } for uq in row_uq]
    cols_meta = []
    for col, j in enumerate(kept_idx):
        a = attrs[j]
        cols_meta.append({
            "col": col, "canonical_id": a["canonical_id"],
            "canonical_text": a["canonical_text"],
            "part": a["bucket"]["part"], "dimension": a["bucket"]["dimension"],
            "num_classes": a["num_classes"],
        })
    meta = {
        "dataset": dataset,
        "shape": [n_img, n_attr],
        "prune": {"tau": tau, "min_df": min_df, "dropped_df": dropped_df,
                  "num_attributes_before": len(attrs), "num_attributes_after": n_attr},
        "num_ones": int(M.sum()),
        "rows": rows_meta,
        "cols": cols_meta,
    }
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    row_sums = M.sum(axis=1)
    col_sums = M.sum(axis=0)
    ones = int(M.sum())
    print("\n" + "=" * 56)
    print(f"  matrix_Label — {dataset}")
    print("=" * 56)
    print(f"  prune                 : tau={tau} min_df={min_df} (df-dropped {dropped_df}; attrs {len(attrs)} → {n_attr})")
    print(f"  shape (images × attrs): {n_img} × {n_attr}")
    print(f"  ones                  : {ones}  (density {ones / (n_img * n_attr) * 100:.2f}%)"
          if n_attr else "  ones                  : 0")
    if n_attr:
        print(f"  attrs / image (row sum): avg={row_sums.mean():.2f} "
              f"min={int(row_sums.min())} max={int(row_sums.max())}")
        print(f"  images / attr (col sum): avg={col_sums.mean():.2f} "
              f"min={int(col_sums.min())} max={int(col_sums.max())}")
        print(f"  all-zero rows         : {int((row_sums == 0).sum())}")
    if missing:
        print(f"  ⚠ uq not in vlm_raw   : {missing}")
    print(f"  matrix                : {out_npy}")
    print(f"  meta                  : {out_meta}")
    print("=" * 56)
    return out_npy


def sweep(dataset, taus):
    images, row_uq, row_of, labels, n_c, attrs = _load_inputs(dataset)
    n_img = len(row_uq)
    print(f"\n  τ-sweep — {dataset}  (NCM=nearest class mean accuracy; baseline τ=0 is full matrix)")
    print("  " + "-" * 64)
    print(f"  {'tau':>5} | {'cols':>6} | {'density%':>8} | {'attrs/img':>9} | "
          f"{'NCM acc':>8} | {'zero-rows':>9}")
    print("  " + "-" * 64)
    for tau in [0.0] + list(taus):
        M, kept_idx, _ = _build_matrix(attrs, n_img, row_of, n_c, tau)
        cols = M.shape[1]
        dens = M.mean() * 100 if cols else 0.0
        api = M.sum(1).mean() if cols else 0.0
        acc = _ncm_accuracy(M, labels)
        zr = int((M.sum(1) == 0).sum()) if cols else n_img
        print(f"  {tau:>5} | {cols:>6} | {dens:>8.3f} | {api:>9.2f} | "
              f"{acc:>8.3f} | {zr:>9}")
    print("  " + "-" * 64)
    print("  Tip: take the knee where cols is already small but NCM has not clearly dropped; "
          "a large zero-rows count means tau is too aggressive (images lose all attributes).")


def main():
    ap = argparse.ArgumentParser(description="Assemble the 0/1 attribute label matrix matrix_Label (optional per-class ratio pruning)")
    ap.add_argument("--dataset", default="cub")
    ap.add_argument("--prune-tau", type=float, default=0.0,
                    help="Per-class ratio threshold; an attribute counts as a class feature only if its "
                         "in-class occurrence ratio >= tau. 0 = no pruning (original behavior)")
    ap.add_argument("--min-df", type=int, default=0,
                    help="Column-support threshold: drop rare attributes appearing in < min_df images. "
                         "2 removes all single-image attributes. 0 = no pruning")
    ap.add_argument("--sweep", type=str, default=None,
                    help="Comma-separated tau list (e.g. '0.02,0.05,0.1,0.2,0.3'); if given, only sweep, no disk write")
    ap.add_argument("--output", type=str, default=None,
                    help="Output file stem (without extension) or full .npy path; default matrix_label/{dataset}.npy")
    args = ap.parse_args()
    if args.sweep:
        sweep(args.dataset, [float(x) for x in args.sweep.split(",") if x.strip()])
    else:
        run(args.dataset, tau=args.prune_tau, min_df=args.min_df, output=args.output)


if __name__ == "__main__":
    main()
