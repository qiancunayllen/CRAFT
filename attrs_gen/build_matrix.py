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

    n_c = {}
    for uq in row_uq:
        n_c[images[uq].get("class_id")] = n_c.get(images[uq].get("class_id"), 0) + 1

    V = json.load(open(glob_p, encoding="utf-8"))
    attrs = sorted(V["attributes"], key=lambda a: a["canonical_id"])
    return images, row_uq, row_of, n_c, attrs


def _build_matrix(attrs, n_img, row_of, n_c):
    kept_idx, kept_uq = [], []
    for j, a in enumerate(attrs):
        uq_lists = [sc["uq_idx"] for sc in a["source_classes"] if n_c.get(sc["class_id"], 0)]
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


def resolve_output_paths(dataset, output=None):
    if output is None:
        return matrix_path(dataset), meta_path(dataset)
    stem = output[:-4] if output.endswith(".npy") else output
    return stem + ".npy", stem + "_meta.json"


def run(dataset, output=None):
    images, row_uq, row_of, n_c, attrs = _load_inputs(dataset)
    n_img = len(row_uq)
    M, kept_idx, missing = _build_matrix(attrs, n_img, row_of, n_c)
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


def main():
    ap = argparse.ArgumentParser(description="Assemble the binary image–concept matrix")
    ap.add_argument("--dataset", default="cub")
    ap.add_argument("--output", type=str, default=None,
                    help="Output file stem (without extension) or full .npy path; default matrix_label/{dataset}.npy")
    args = ap.parse_args()
    run(args.dataset, output=args.output)


if __name__ == "__main__":
    main()
