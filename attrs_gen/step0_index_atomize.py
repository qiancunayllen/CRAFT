import argparse
import json
import logging
import os
import re
import statistics
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

import inflect
try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_INFLECT = inflect.engine()

from attrs_gen.configs import get_spec


def vlm_raw_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "vlm_raw", f"{dataset}.jsonl")


def index_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step0_index", f"{dataset}.json")


def atomic_raw_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step0_atomic_raw", f"{dataset}.jsonl")


def atomic_log_path(dataset, stamp):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step0_atomic_raw", "logs", f"{dataset}_{stamp}.log")


def atomic_index_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step0_atomic", f"{dataset}.json")


def _parent_class(dataset):
    return get_spec(dataset).parent_class


def iter_records(path):
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def _singularize_token(tok):
    if len(tok) <= 3:
        return tok
    if tok.endswith("ss") or tok.endswith("us") or tok.endswith("is"):
        return tok
    s = _INFLECT.singular_noun(tok)
    return s if s else tok


def scrub_brands(text, blocklist):
    if not blocklist or not text:
        return text
    s = text
    for brand in blocklist:
        s = re.sub(r"(?i)\b" + re.escape(brand) + r"\b", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def normalize_attr(attr):
    s = (attr or "").lower().strip()
    s = s.strip(" .,:;\"'`")
    s = re.sub(r"\s+", " ", s)
    if not s:
        return ""
    toks = [_singularize_token(t) for t in s.split(" ")]
    return " ".join(t for t in toks if t).strip()


def _attr_stats(counts):
    if not counts:
        return OrderedDict([("avg", 0.0), ("min", 0), ("max", 0), ("std", 0.0)])
    return OrderedDict([
        ("avg", round(statistics.fmean(counts), 2)),
        ("min", min(counts)),
        ("max", max(counts)),
        ("std", round(statistics.pstdev(counts), 2)),
    ])


def inline_int_arrays(text):
    return re.sub(
        r"\[[\d,\s]+\]",
        lambda m: "[" + ", ".join(re.findall(r"\d+", m.group(0))) + "]",
        text,
    )


def _serialize_classes(class_attr_pairs):
    out_classes = []
    img_seen = set()
    n_rows = 0
    per_class = []
    for cid, cname, attrs in class_attr_pairs:
        items = sorted(attrs.items(), key=lambda kv: (-len(kv[1]), kv[0]))
        attr_list = [
            OrderedDict([("id", i), ("attr", k), ("uq_idx", sorted(v))])
            for i, (k, v) in enumerate(items)
        ]
        uq_in_class = set()
        for _, v in items:
            uq_in_class |= v
        img_seen |= uq_in_class
        n_rows += len(attr_list)
        per_class.append(len(attr_list))
        out_classes.append(OrderedDict([
            ("class_id", cid),
            ("class_name", cname),
            ("num_images", len(uq_in_class)),
            ("num_attributes", len(attr_list)),
            ("attributes", attr_list),
        ]))
    return out_classes, n_rows, img_seen, per_class


def _write_index(dataset, out_classes, img_seen, per_class, rows_before, out_path):
    payload = OrderedDict([
        ("dataset", dataset),
        ("num_classes", len(out_classes)),
        ("num_images", len(img_seen)),
        ("num_attribute_rows_before", rows_before),
        ("num_attribute_rows", sum(per_class)),
        ("attrs_per_class", _attr_stats(per_class)),
        ("classes", out_classes),
    ])
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(inline_int_arrays(json.dumps(payload, ensure_ascii=False, indent=2)))
    return payload


def _load_index(dataset):
    src = index_path(dataset)
    if not os.path.exists(src):
        raise FileNotFoundError(f"step0 inverted index not found: {src} (run step0 index first)")
    with open(src, encoding="utf-8") as f:
        return json.load(f)


def cmd_index(args):
    src = vlm_raw_path(args.dataset)
    if not os.path.exists(src):
        raise FileNotFoundError(f"VLM raw not found: {src} (run attrs_gen.VLM_Generation first)")

    records = list(iter_records(src))
    raw_attr_count = sum(len(r.get("attrs", [])) for r in records)

    blocklist = get_spec(args.dataset).brand_blocklist

    classes = {}
    for r in records:
        cid, uq = r.get("class_id"), r.get("uq_idx")
        if cid is None or uq is None:
            continue
        bucket = classes.setdefault(cid, {"class_name": r.get("class_name", ""), "attrs": {}})
        for raw_attr in r.get("attrs", []):
            key = normalize_attr(scrub_brands(raw_attr, blocklist))
            if key:
                bucket["attrs"].setdefault(key, set()).add(int(uq))

    pairs = [(cid, classes[cid]["class_name"], classes[cid]["attrs"]) for cid in sorted(classes)]
    out_classes, _, img_seen, per_class = _serialize_classes(pairs)
    out_path = index_path(args.dataset)
    payload = _write_index(args.dataset, out_classes, img_seen, per_class, raw_attr_count, out_path)

    n_rows = payload["num_attribute_rows"]
    folded = raw_attr_count - n_rows
    n_sing = sum(1 for c in payload["classes"] for a in c["attributes"] if len(a["uq_idx"]) == 1)
    st = payload["attrs_per_class"]
    print("\n" + "=" * 56)
    print(f"  step0 (index) summary — {args.dataset}")
    print("=" * 56)
    print(f"  images                : {payload['num_images']}")
    print(f"  classes               : {payload['num_classes']}")
    print(f"  attr rows (before)    : {raw_attr_count}")
    print(f"  attr rows (after)     : {n_rows}")
    print(f"  mechanically folded   : {folded}  ({folded / raw_attr_count * 100:.1f}% of raw)")
    print(f"  attrs / class         : avg={st['avg']} min={st['min']} max={st['max']} std={st['std']}")
    print(f"  singleton rows (freq=1): {n_sing}  ({n_sing / n_rows * 100:.1f}% of rows, all retained)")
    print(f"  output                : {out_path}")
    print("=" * 56)
    return out_path


ATOMIZE_PROMPT = '''You are normalizing visual attribute descriptions for a "{parent_class}" image.
Each input line describes one observation but may bundle multiple atomic features.

Your job: rewrite each line into ZERO OR MORE atomic attribute strings.

An atomic attribute is:
  - One body part (or one named sub-region of one part)
  - One feature dimension
  - Any number of consistent values on that dimension

FEATURE DIMENSIONS
  color   — black, white, brown, dark, pale, mottled, rufous, ...
  shape   — long, short, narrow, wide, rounded, pointed, hooked, straight, curved, ...
  texture — smooth, glossy, downy, webbed, scaly, bare, ...
  pattern — striped, streaked, spotted, barred, uniform, plain, mottled, ...

REWRITE RULES

1. SPLIT when the line contains MORE THAN ONE part:
   - "dark brown head and neck"        -> ["dark brown head", "dark brown neck"]
   - "black beak with pale tip"        -> ["black beak", "pale beak tip"]
   - "rounded wing with white leading edge"
                                       -> ["rounded wing", "white wing leading edge"]

2. SPLIT when the line contains MORE THAN ONE dimension on the same part:
   - "uniform dark wingtip"            -> ["uniform wingtip", "dark wingtip"]   (pattern + color)
   - "smooth black bill"               -> ["smooth bill", "black bill"]         (texture + color)

3. KEEP as one atom when multiple words describe the SAME dimension:
   - "long narrow wingtip"  stays as one atom  (both = shape)
   - "dark brown head"      stays as one atom  (both = color; "dark" modifies "brown")

4. STRIP forbidden modifiers; keep the rest if a valid atom remains:
   - Visibility / occlusion:   "partially visible", "barely visible", "obscured by ..."
   - Position vs other parts:  "beneath body", "above water", "behind wing"
   - Behavioral / functional:  "used for grasping", "spread for flight"
   - Bare existence / absence: "has a beak", "no streaks", "lacks crest"

5. DROP entirely (emit no atom) when after stripping nothing remains:
   - "foot partially visible"                         -> no atom
   - "webbed foot partially visible beneath body"     -> ["webbed foot"]

6. CANONICALIZE anatomical synonyms (one form only):
   bill -> beak,  plumage -> feathers,  breast -> chest

OUTPUT - JSON only, no commentary:
{{
  "atoms":   [{{"from_id": <int>, "text": "<atomic string>"}}, ...],
  "dropped": [{{"from_id": <int>, "reason": "<short reason>"}}]
}}

A single input id may produce multiple atoms or zero atoms. Do not invent ids.

INPUT (list of "[id] text"):
{attr_list}
'''

ATOMIZE_SCHEMA = {
    "type": "object",
    "properties": {
        "atoms": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"from_id": {"type": "integer"}, "text": {"type": "string"}},
                "required": ["from_id", "text"],
                "additionalProperties": False,
            },
        },
        "dropped": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"from_id": {"type": "integer"}, "reason": {"type": "string"}},
                "required": ["from_id", "reason"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["atoms", "dropped"],
    "additionalProperties": False,
}


def load_dotenv_once():
    env_path = os.path.join(REPO_ROOT, ".env")
    if not os.path.exists(env_path):
        return
    try:
        from dotenv import load_dotenv
        load_dotenv(env_path)
        return
    except ImportError:
        pass
    with open(env_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, val = line.partition("=")
            key, val = key.strip(), val.strip().strip('"').strip("'")
            if key and val and key not in os.environ:
                os.environ[key] = val


class FatalLLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, model=None, base_url=None, api_key=None,
                 max_retries=5, backoff=2.0, timeout=120.0):
        load_dotenv_once()
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "openai SDK not installed. Run `pip install 'openai>=1.0'`."
            ) from e
        self.model = model or os.environ.get("OPENAI_LLM_MODEL")
        if not self.model:
            raise RuntimeError("OPENAI_LLM_MODEL is not set (set the model name in .env).")
        base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not found. Set it in .env (see .env.template).")
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.max_retries = max(1, int(max_retries))
        self.backoff = float(backoff)

    @staticmethod
    def _is_fatal(e):
        if getattr(e, "status_code", None) in (401, 402, 403, 404):
            return True
        return "insufficient_quota" in str(e)

    def chat(self, prompt, temperature=0.0, max_tokens=8192,
             json_schema=None, schema_name="response"):
        kwargs = dict(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=temperature,
            max_completion_tokens=max_tokens,
        )
        if json_schema is not None:
            kwargs["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": schema_name, "strict": True, "schema": json_schema},
            }
        last_err = None
        for attempt in range(self.max_retries):
            try:
                resp = self.client.chat.completions.create(**kwargs)
                if isinstance(resp, str):
                    raise RuntimeError(f"create returned a string instead of a response object (first 300 chars): {resp[:300]!r}")
                if not resp.choices:
                    raise RuntimeError(f"response has no choices: {resp!r}")
                return resp.choices[0].message.content or ""
            except Exception as e:
                if self._is_fatal(e):
                    raise FatalLLMError(
                        f"fatal LLM error ({type(e).__name__} "
                        f"status={getattr(e, 'status_code', None)}, stopping run): {e}") from e
                last_err = e
                if attempt < self.max_retries - 1:
                    time.sleep(self.backoff * (2 ** attempt))
        raise RuntimeError(f"LLM call failed (after {self.max_retries} retries): {last_err}") from last_err


class RunLogger:
    def __init__(self, dataset):
        self.stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = atomic_log_path(dataset, self.stamp)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        logger = logging.getLogger(f"step0.atomize.{dataset}.{self.stamp}")
        logger.setLevel(logging.INFO)
        logger.propagate = False
        for h in list(logger.handlers):
            logger.removeHandler(h)
            h.close()
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s",
                                datefmt="%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(self.path, mode="w", encoding="utf-8")
        fh.setFormatter(fmt)
        logger.addHandler(fh)
        self._log = logger

    def config(self, **fields):
        self._log.info("=" * 64)
        self._log.info("RUN START")
        for k, v in fields.items():
            self._log.info("  %s = %s", k, v)
        self._log.info("-" * 64)

    def first_prompt(self, class_id, class_name, prompt):
        self._log.info("FIRST-CALL PROMPT (substituted; verify field injection)")
        self._log.info("  class_id=%s class_name='%s'", class_id, class_name)
        self._log.info("----- PROMPT BEGIN -----\n%s\n----- PROMPT END -----", prompt)

    def success(self, class_id, class_name, n_in, n_atoms, n_dropped):
        self._log.info("OK      class=%s name='%s' in=%d atoms=%d dropped=%d",
                       class_id, class_name, n_in, n_atoms, n_dropped)

    def failure(self, class_id, class_name, error):
        self._log.error("FAIL    class=%s name='%s' error=%s: %s",
                         class_id, class_name, type(error).__name__, error)

    def summary(self, ok, api_fail, total_records):
        self._log.info("-" * 64)
        self._log.info("RUN END  ok=%d api_fail=%d total_records=%d", ok, api_fail, total_records)
        self._log.info("=" * 64)

    def close(self):
        for h in list(self._log.handlers):
            h.close()
            self._log.removeHandler(h)


def _append_record(path, record):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _parse_atoms(content):
    try:
        obj = json.loads(content)
    except (json.JSONDecodeError, TypeError) as e:
        raise ValueError(f"content is not valid JSON: {e}") from e
    if not isinstance(obj, dict) or not isinstance(obj.get("atoms"), list):
        raise ValueError("missing 'atoms' array")
    return obj["atoms"], obj.get("dropped", []) or []


def cmd_atomize(args):
    index = _load_index(args.dataset)
    parent_class = _parent_class(args.dataset)
    prompt_tmpl = get_spec(args.dataset).prompts.get("atomize", ATOMIZE_PROMPT)
    out_path = atomic_raw_path(args.dataset)
    done = {r["class_id"] for r in iter_records(out_path) if "class_id" in r}

    pending = [c for c in index["classes"] if c["class_id"] not in done]
    if args.limit is not None:
        pending = pending[:args.limit]

    print(f"[step0.atomize] {args.dataset}: {len(index['classes'])} classes, "
          f"{len(done)} done, {len(pending)} to do | parent_class={parent_class!r}")
    if not pending:
        print("[step0.atomize] nothing to do.")
        return out_path

    client = LLMClient()
    print(f"[step0.atomize] model={client.model}")
    logger = RunLogger(args.dataset)
    logger.config(dataset=args.dataset, model=client.model, parent_class=parent_class,
                  workers=args.workers, todo=len(pending), output=out_path)
    print(f"[step0.atomize] log → {logger.path}")

    prompt_lock = threading.Lock()
    prompt_logged = {"done": False}

    def render_prompt(attributes):
        attr_list = "\n".join(f'[{a["id"]}] {a["attr"]}' for a in attributes)
        return prompt_tmpl.format(parent_class=parent_class, attr_list=attr_list)

    def work(cls):
        cid, cname = cls["class_id"], cls["class_name"]
        attrs = cls["attributes"]
        chunk = max(1, args.atomize_chunk)
        all_atoms, all_dropped, contents = [], [], []
        for i in range(0, len(attrs), chunk):
            prompt = render_prompt(attrs[i:i + chunk])
            with prompt_lock:
                if not prompt_logged["done"]:
                    prompt_logged["done"] = True
                    logger.first_prompt(cid, cname, prompt)
            content = client.chat(prompt, temperature=args.temperature,
                                  json_schema=ATOMIZE_SCHEMA, schema_name="atomization")
            atoms, dropped = _parse_atoms(content)
            all_atoms.extend(atoms)
            all_dropped.extend(dropped)
            contents.append(content)
        return cls, contents, all_atoms, all_dropped

    ok = api_fail = 0
    bar = tqdm(total=len(pending), desc=f"atomize {args.dataset}", unit="cls") if tqdm else None

    def report(msg, err=False):
        if bar:
            bar.write(msg, file=sys.stderr if err else sys.stdout)
        else:
            print(msg, file=sys.stderr if err else sys.stdout)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, cls): cls for cls in pending}
        for fut in as_completed(futs):
            cls = futs[fut]
            cid, cname = cls["class_id"], cls["class_name"]
            try:
                _, contents, atoms, dropped = fut.result()
            except FatalLLMError as e:
                report(f"  ⛔ fatal error, stopping this run: {e}", err=True)
                logger.failure(cid, cname, e)
                for f in futs:
                    f.cancel()
                break
            except Exception as e:
                api_fail += 1
                logger.failure(cid, cname, e)
                report(f"  ✗ class {cid} {cname}: {type(e).__name__}: {e}", err=True)
            else:
                _append_record(out_path, {
                    "class_id": cid, "class_name": cname,
                    "num_attributes": cls["num_attributes"],
                    "atoms": atoms, "dropped": dropped,
                    "content": contents, "model": client.model,
                })
                ok += 1
                logger.success(cid, cname, cls["num_attributes"], len(atoms), len(dropped))
                if args.verbose:
                    report(f"  ✓ class {cid:>4} {cname:<26} "
                           f"({cls['num_attributes']} in → {len(atoms)} atoms, {len(dropped)} dropped)")
            if bar:
                bar.update(1)
                bar.set_postfix(ok=ok, api_fail=api_fail)

    if bar:
        bar.close()
    logger.summary(ok=ok, api_fail=api_fail, total_records=len(done) + ok)
    logger.close()
    print(f"[step0.atomize] done: {ok} ok, {api_fail} api_fail → {out_path}")
    return out_path


def cmd_apply(args):
    index = _load_index(args.dataset)
    raw_path = atomic_raw_path(args.dataset)
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"atomization raw not found: {raw_path} (run step0 atomize first)")
    raw_by_class = {r["class_id"]: r for r in iter_records(raw_path) if "class_id" in r}

    n_split = n_dropped_total = n_kept_unmentioned = 0
    pairs = []
    for cls in index["classes"]:
        cid = cls["class_id"]
        raw = raw_by_class.get(cid)
        atoms_by_from = {}
        dropped_ids = set()
        if raw:
            for a in raw.get("atoms", []):
                fid = a.get("from_id")
                txt = normalize_attr(a.get("text", ""))
                if fid is not None and txt:
                    atoms_by_from.setdefault(fid, []).append(txt)
            dropped_ids = {d.get("from_id") for d in raw.get("dropped", [])
                           if d.get("from_id") is not None}

        fold = {}
        for attr in cls["attributes"]:
            aid = attr["id"]
            uq = set(attr["uq_idx"])
            if aid in atoms_by_from:
                targets = atoms_by_from[aid]
                if len(targets) > 1:
                    n_split += 1
            elif aid in dropped_ids:
                n_dropped_total += 1
                continue
            else:
                if raw is not None:
                    n_kept_unmentioned += 1
                t = normalize_attr(attr["attr"])
                targets = [t] if t else []
            for t in targets:
                if t:
                    fold.setdefault(t, set()).update(uq)
        pairs.append((cid, cls["class_name"], fold))

    out_classes, n_rows, img_seen, per_class = _serialize_classes(pairs)
    out_path = atomic_index_path(args.dataset)
    payload = _write_index(args.dataset, out_classes, img_seen, per_class,
                           index["num_attribute_rows"], out_path)

    st = payload["attrs_per_class"]
    n_done = len(raw_by_class)
    print("\n" + "=" * 56)
    print(f"  step0 (atomized index) summary — {args.dataset}")
    print("=" * 56)
    print(f"  classes atomized      : {n_done}/{len(index['classes'])}"
          f"{'  (partial; the rest kept as-is)' if n_done < len(index['classes']) else ''}")
    print(f"  attr rows (before)    : {index['num_attribute_rows']}")
    print(f"  attr rows (after)     : {n_rows}")
    print(f"  ids split (>1 atom)   : {n_split}")
    print(f"  ids dropped           : {n_dropped_total}")
    print(f"  ids kept (unmentioned): {n_kept_unmentioned}")
    print(f"  attrs / class         : avg={st['avg']} min={st['min']} max={st['max']} std={st['std']}")
    print(f"  output                : {out_path}")
    print("=" * 56)
    return out_path


def cmd_all(args):
    cmd_index(args)
    cmd_atomize(args)
    cmd_apply(args)


def main():
    ap = argparse.ArgumentParser(
        description="Data cleaning step0: per-class inverted index (deterministic) + attribute atomization (LLM)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_idx = sub.add_parser("index", help="(a) per-class deterministic inverted index (no LLM)")
    p_idx.add_argument("--dataset", default="cub")

    p_atom = sub.add_parser("atomize", help="(b) atomize per class via LLM, writing raw output")
    p_atom.add_argument("--dataset", default="cub")
    p_atom.add_argument("--limit", type=int, default=None, help="only run the first N unfinished classes (smoke test)")
    p_atom.add_argument("--workers", type=int, default=4)
    p_atom.add_argument("--temperature", type=float, default=0.0)
    p_atom.add_argument("--atomize-chunk", type=int, default=150,
                        help="how many attribute lines per class to send to the LLM per chunk (avoids truncating large classes past max_tokens)")
    p_atom.add_argument("--verbose", action="store_true")

    p_app = sub.add_parser("apply", help="(b) re-fold atoms/dropped into an atomized index")
    p_app.add_argument("--dataset", default="cub")

    p_all = sub.add_parser("all", help="run index -> atomize -> apply in sequence")
    p_all.add_argument("--dataset", default="cub")
    p_all.add_argument("--limit", type=int, default=None)
    p_all.add_argument("--workers", type=int, default=4)
    p_all.add_argument("--temperature", type=float, default=0.0)
    p_all.add_argument("--atomize-chunk", type=int, default=150,
                       help="how many attribute lines per class to send to the LLM per chunk (avoids truncating large classes past max_tokens)")
    p_all.add_argument("--verbose", action="store_true")

    args = ap.parse_args()
    {"index": cmd_index, "atomize": cmd_atomize, "apply": cmd_apply, "all": cmd_all}[args.cmd](args)


if __name__ == "__main__":
    main()
