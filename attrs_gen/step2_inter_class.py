import argparse
import json
import logging
import os
import sys
import threading
import time
from collections import OrderedDict, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

from attrs_gen.step1_intra_class import (
    repair_groups, validate_groups, _head_key, _group_ids, _group_label, MERGE_SCHEMA_CANON,
)
from attrs_gen.step0_index_atomize import normalize_attr

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from attrs_gen.configs import get_spec
from attrs_gen.configs.base import taxonomy_vocab


def step1_merged_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step1_merged", f"{dataset}.json")


def pool_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step2_pool", f"{dataset}.json")


def llm_raw_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step2_llm_raw", f"{dataset}.jsonl")


def llm_log_path(dataset, stamp):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step2_llm_raw", "logs", f"{dataset}_{stamp}.log")


def global_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step2_global", f"{dataset}.json")


def taxonomy_path(dataset):
    spec_tax = get_spec(dataset).taxonomy
    if spec_tax:
        return spec_tax
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "taxonomy", f"{dataset}.json")


STEP2_PROMPT = '''You are deduplicating atomic visual attributes from a POOL collected across
MULTIPLE classes. Each input is "[id] text". Group ids that describe the SAME
visual feature, regardless of which class they came from.

TARGET
Same philosophy as intra-class: merge when unsure about REGION; do NOT merge
when unsure about VALUE. Expect ~30–50% pool reduction.

TAXONOMY (authoritative reference):
{taxonomy}

A group is VALID only if every pair (i, j) in it satisfies ALL of:

(A) SAME REGION
    - Anatomically equivalent per taxonomy.part_equivalences.
    - OR sub-region absorbed into parent per
      taxonomy.sub_region_rules.absorb_into_parent_when_same_value.
    - Terms in taxonomy.sub_region_rules.always_keep_separate_from_parent
      NEVER merge with their parent.

(B) SAME DIMENSION (color / shape / pattern / texture / size)
    Never cross dimensions. "dark"/"pale"/"rich" are still color.

(C) SAME VALUE
    - Color: same taxonomy.color_families bucket → MAY merge;
      different buckets → NEVER merge.
    - Shape: same taxonomy.shape_synonyms row → MAY merge;
      pair in taxonomy.shape_opposites → NEVER merge.
    - Pattern: same rule with pattern_synonyms / pattern_opposites.

CRITICAL — DO NOT use species knowledge to merge
The pool spans many species. Judge equivalence ONLY from the attribute text and
the taxonomy. Do not assume "this species typically has X color" to bridge
descriptions that the text itself does not justify.

VERIFICATION
Constraint must hold for ALL PAIRS, not just adjacent ones. If any pair fails,
split the group.

OUTPUT — JSON only:
{{"groups": [[<id>, <id>, ...], [<id>, ...], ...]}}
- Groups need ≥2 ids; singletons omitted; each id appears at most once.

INPUT (list of "[id] text"):
{attr_list}
'''

MERGE_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
    },
    "required": ["groups"],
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


def _split_openai_errors():
    retryable, fatal = [], []
    try:
        import openai
        for name in ("RateLimitError", "APITimeoutError", "APIConnectionError",
                     "InternalServerError"):
            err = getattr(openai, name, None)
            if err is not None:
                retryable.append(err)
        for name in ("AuthenticationError", "PermissionDeniedError",
                     "BadRequestError", "NotFoundError"):
            err = getattr(openai, name, None)
            if err is not None:
                fatal.append(err)
    except ImportError:
        pass
    return tuple(retryable), tuple(fatal)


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
            raise RuntimeError("OPENAI_LLM_MODEL not set (put the model name in .env).")
        base_url = base_url or os.environ.get("OPENAI_BASE_URL")
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError("OPENAI_API_KEY not found. Please set it in .env (see .env.template).")
        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.max_retries = max(1, int(max_retries))
        self.backoff = float(backoff)
        self._retryable, self._fatal = _split_openai_errors()

    def chat(self, prompt, temperature=0.0, max_tokens=16384,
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
                if not resp.choices:
                    raise RuntimeError(f"response has no choices: {resp!r}")
                if resp.choices[0].finish_reason == "length":
                    raise RuntimeError(f"output truncated (finish_reason=length, max_tokens={max_tokens}); "
                                       f"bucket too large, use a smaller chunk")
                return resp.choices[0].message.content or ""
            except self._fatal as e:
                raise RuntimeError(f"fatal LLM call error ({type(e).__name__}, not retried): {e}") from e
            except Exception as e:
                last_err = e
                if attempt < self.max_retries - 1:
                    time.sleep(self.backoff * (2 ** attempt))
        raise RuntimeError(f"LLM call failed (retried {self.max_retries} times): {last_err}") from last_err


class RunLogger:
    def __init__(self, dataset):
        self.stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = llm_log_path(dataset, self.stamp)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        logger = logging.getLogger(f"step2.inter_class.{dataset}.{self.stamp}")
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

    def first_prompt(self, bucket, prompt):
        self._log.info("FIRST-CALL PROMPT (bucket=%s)", bucket)
        self._log.info("----- PROMPT BEGIN -----\n%s\n----- PROMPT END -----", prompt)

    def success(self, bucket, n_in, n_groups):
        self._log.info("OK      bucket=%-22s in=%d groups=%d", bucket, n_in, n_groups)

    def failure(self, bucket, error):
        self._log.error("FAIL    bucket=%-22s error=%s: %s", bucket, type(error).__name__, error)

    def repaired(self, bucket, actions):
        self._log.warning("REPAIR  bucket=%-22s changes=%d", bucket, len(actions))
        for a in actions:
            self._log.warning("          - %s", a)

    def invalid(self, bucket, errors):
        self._log.error("INVALID bucket=%-22s reasons=%d", bucket, len(errors))
        for r in errors:
            self._log.error("          - %s", r)

    def summary(self, ok, api_fail, invalid, repaired, total):
        self._log.info("-" * 64)
        self._log.info("RUN END  ok=%d api_fail=%d invalid=%d repaired=%d total_buckets=%d",
                       ok, api_fail, invalid, repaired, total)
        self._log.info("=" * 64)

    def close(self):
        for h in list(self._log.handlers):
            h.close()
            self._log.removeHandler(h)


_COLOR_MODIFIERS = {"dark", "pale", "light", "rich", "deep", "bright"}
_TEXTURE_TERMS = {"smooth", "glossy", "downy", "webbed", "scaly", "bare", "fluffy",
                  "silky", "velvety", "spiny", "wrinkled", "rough", "matte"}

_GENERIC_TEXTURES = set(_TEXTURE_TERMS) | {
    "bumpy", "granular", "ribbed", "ridged", "leathery", "hairy", "fuzzy",
    "furry", "slimy", "moist", "wet", "dry", "coarse", "pebbled", "beaded", "knobby",
}
_GENERIC_COLORS = {
    "red", "orange", "yellow", "green", "blue", "purple", "pink", "brown",
    "black", "white", "gray", "grey", "tan", "cream", "beige", "olive",
    "silver", "gold", "golden", "reddish", "greenish", "bluish", "yellowish",
    "brownish", "grayish", "pinkish", "purplish", "lime", "turquoise", "teal",
}
_GENERIC_SHAPES = {
    "round", "rounded", "oval", "circular", "elongated", "pointed", "curved",
    "straight", "flat", "conical", "cylindrical", "hooked", "forked", "tapered",
    "tapering", "triangular", "hexagonal", "bulbous", "slender", "broad",
    "narrow", "stubby", "spiky", "coiled", "curled", "fan-shaped", "branched",
    "blunt", "wide", "thin", "thick", "long", "short", "stout",
}
_GENERIC_PATTERNS = {
    "spotted", "speckled", "dotted", "striped", "streaked", "barred", "banded",
    "ringed", "mottled", "marbled", "blotched", "blotchy", "patterned", "plain",
    "uniform", "veined", "netted", "spotty", "checkered", "scalloped",
}


def _has_taxonomy(dataset):
    return os.path.exists(taxonomy_path(dataset))


def _load_taxonomy(dataset):
    path = taxonomy_path(dataset)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"taxonomy not found: {path} (both the step2 prompt and bucketing depend on it)")
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _norm_tokens(term):
    return normalize_attr(term).split()


def _build_tagger(tax):
    if tax is None:
        return ([],
                set(_GENERIC_COLORS) | _COLOR_MODIFIERS,
                set(_GENERIC_SHAPES),
                set(_GENERIC_PATTERNS),
                set(_GENERIC_TEXTURES))
    part_terms = []
    for bucket, terms in tax.get("part_equivalences", {}).items():
        for t in terms:
            toks = _norm_tokens(t)
            if toks:
                part_terms.append((toks, bucket))
    for sub in tax.get("sub_region_rules", {}).get("always_keep_separate_from_parent", []):
        if " whose " in sub or sub.startswith("any "):
            continue
        toks = _norm_tokens(sub)
        if toks:
            part_terms.append((toks, " ".join(toks)))
    part_terms.sort(key=lambda kv: -len(kv[0]))

    def _words(groups):
        s = set()
        for row in groups:
            for term in row:
                s.update(_norm_tokens(term))
        return s

    color = set(_COLOR_MODIFIERS)
    for fam in tax.get("color_families", {}).values():
        for term in fam:
            color.update(_norm_tokens(term))
    shape = _words(tax.get("shape_synonyms", []))
    pattern = _words(tax.get("pattern_synonyms", []))
    texture = set(_TEXTURE_TERMS) | _words(tax.get("texture_synonyms", []))
    return part_terms, color, shape, pattern, texture


def _is_subseq(needle, hay):
    n, h = len(needle), len(hay)
    if n == 0 or n > h:
        return False
    for i in range(h - n + 1):
        if hay[i:i + n] == needle:
            return True
    return False


def bucket_of(text, tagger, head_key_fn=None):
    part_terms, color, shape, pattern, texture = tagger
    toks = text.lower().split()
    if not toks:
        part = "unknown"
    elif head_key_fn is not None:
        part = head_key_fn(text)
    else:
        part = toks[-1]
    for phrase, label in part_terms:
        if _is_subseq(phrase, toks):
            part = label
            break
    dim = "other"
    tokset = set(toks)
    if tokset & color:
        dim = "color"
    elif tokset & shape:
        dim = "shape"
    elif tokset & pattern:
        dim = "pattern"
    elif tokset & texture:
        dim = "texture"
    return part, dim


def _append_record(path, record):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _iter_records(path):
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


def _inline_int_arrays(text):
    return __import__("re").sub(
        r"\[[\d,\s]+\]",
        lambda m: "[" + ", ".join(__import__("re").findall(r"\d+", m.group(0))) + "]",
        text,
    )


def _bucket_key(part, dim):
    return f"{part}|{dim}"


def _total_support(entry):
    return sum(len(sc["uq_idx"]) for sc in entry["source_classes"])


def cmd_pool(args):
    src = step1_merged_path(args.dataset)
    if not os.path.exists(src):
        raise FileNotFoundError(f"step1 output not found: {src} (run attrs_gen.step1_intra_class first)")
    print(f"[step2.pool] input: {os.path.relpath(src, REPO_ROOT)}")
    with open(src, encoding="utf-8") as f:
        merged = json.load(f)
    has_tax = _has_taxonomy(args.dataset)
    tagger = _build_tagger(_load_taxonomy(args.dataset) if has_tax else None)

    guard = get_spec(args.dataset).headnoun_guard
    use_canon = bool(getattr(args, "enable_guard", 0) and guard and not has_tax)
    head_key_fn = None
    if use_canon:
        ps, ip = guard.get("part_synonyms", {}), guard.get("irregular_plural", {})
        head_key_fn = lambda t: _head_key(t, ps, ip)

    agg = {}
    for c in merged["classes"]:
        cid, cname = c["class_id"], c["class_name"]
        for a in c["attributes"]:
            t = a["attr"]
            by_class = agg.setdefault(t, {})
            slot = by_class.setdefault(cid, [cname, set()])
            slot[1].update(a["uq_idx"])

    entries = []
    for text, by_class in agg.items():
        part, dim = bucket_of(text, tagger, head_key_fn)
        source_classes = [
            OrderedDict([("class_id", cid), ("class_name", v[0]), ("uq_idx", sorted(v[1]))])
            for cid, v in sorted(by_class.items())
        ]
        entries.append(OrderedDict([
            ("text", text),
            ("bucket", OrderedDict([("part", part), ("dimension", dim)])),
            ("source_classes", source_classes),
        ]))
    entries.sort(key=lambda e: (-_total_support(e), e["text"]))
    for i, e in enumerate(entries):
        e["global_id"] = i
        e.move_to_end("global_id", last=False)

    by_bucket = defaultdict(int)
    for e in entries:
        by_bucket[_bucket_key(e["bucket"]["part"], e["bucket"]["dimension"])] += 1
    n_unknown = sum(n for k, n in by_bucket.items() if k.startswith("unknown|"))
    n_other = sum(n for k, n in by_bucket.items() if k.endswith("|other"))

    payload = OrderedDict([
        ("dataset", args.dataset),
        ("num_attributes", len(entries)),
        ("num_buckets", len(by_bucket)),
        ("attributes", entries),
    ])
    out_path = pool_path(args.dataset)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_inline_int_arrays(json.dumps(payload, ensure_ascii=False, indent=2)))

    rows_in = sum(c["num_attributes"] for c in merged["classes"])
    print("\n" + "=" * 56)
    print(f"  step2 pool summary — {args.dataset}")
    print("=" * 56)
    print(f"  step1 attr rows (in)  : {rows_in}  (across {merged['num_classes']} classes)")
    print(f"  unique strings (pool) : {len(entries)}  (after string-level cross-class aggregation)")
    print(f"  taxonomy / head_canon : {'on' if has_tax else 'off'} / "
          f"{'on' if use_canon else 'off'}")
    print(f"  buckets               : {len(by_bucket)}")
    print(f"  unbucketed part=unknown: {n_unknown}  | dimension=other: {n_other}")
    top = sorted(by_bucket.items(), key=lambda kv: -kv[1])[:8]
    print(f"  largest buckets       : {top}")
    print(f"  output                : {out_path}")
    print("=" * 56)
    return out_path


def _load_pool(dataset):
    p = pool_path(dataset)
    if not os.path.exists(p):
        raise FileNotFoundError(f"pool not found: {p} (run step2 pool first)")
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _preparse_groups(content):
    try:
        obj = json.loads(content)
    except (json.JSONDecodeError, TypeError) as e:
        raise ValueError(f"content is not valid JSON: {e}") from e
    if not isinstance(obj, dict) or not isinstance(obj.get("groups"), list):
        raise ValueError("missing 'groups' array")
    return obj["groups"]


def cmd_llm(args):
    pool = _load_pool(args.dataset)
    prompt_tmpl = get_spec(args.dataset).prompts.get("inter", STEP2_PROMPT)
    taxonomy = (json.dumps(_load_taxonomy(args.dataset), ensure_ascii=False, indent=2)
                if "{taxonomy}" in prompt_tmpl else "")
    use_canonical = "canonical_text" in prompt_tmpl
    schema = MERGE_SCHEMA_CANON if use_canonical else MERGE_SCHEMA
    min_size = 1 if use_canonical else 2
    vocab = taxonomy_vocab(taxonomy_path(args.dataset))

    buckets = defaultdict(list)
    for e in pool["attributes"]:
        buckets[_bucket_key(e["bucket"]["part"], e["bucket"]["dimension"])].append(e)
    todo_keys = sorted(k for k, v in buckets.items() if len(v) >= 2)

    out_path = llm_raw_path(args.dataset)
    done = {r["bucket"] for r in _iter_records(out_path) if "bucket" in r}
    pending = [k for k in todo_keys if k not in done]
    if args.limit is not None:
        pending = pending[:args.limit]

    n_single = sum(1 for v in buckets.values() if len(v) < 2)
    print(f"[step2.llm] {args.dataset}: {len(buckets)} buckets "
          f"({len(todo_keys)} mergeable, {n_single} singleton-buckets), "
          f"{len(done)} done, {len(pending)} to do")
    if not pending:
        print("[step2.llm] nothing to do.")
        return out_path

    client = LLMClient()
    print(f"[step2.llm] model={client.model}")
    logger = RunLogger(args.dataset)
    logger.config(dataset=args.dataset, model=client.model, workers=args.workers,
                  buckets_total=len(buckets), mergeable=len(todo_keys), todo=len(pending))
    print(f"[step2.llm] log → {logger.path}")

    prompt_lock = threading.Lock()
    prompt_logged = {"done": False}

    def work(key):
        items = buckets[key]
        items_sorted = sorted(items, key=lambda e: e["text"])
        chunks = [items_sorted[i:i + args.chunk]
                  for i in range(0, len(items_sorted), args.chunk)] or [items_sorted]
        all_groups, contents = [], []
        for ch in chunks:
            attr_list = "\n".join(f'[{e["global_id"]}] {e["text"]}' for e in ch)
            prompt = prompt_tmpl.format(taxonomy=taxonomy, attr_list=attr_list, **vocab)
            with prompt_lock:
                if not prompt_logged["done"]:
                    prompt_logged["done"] = True
                    logger.first_prompt(key, prompt)
            content = client.chat(prompt, temperature=args.temperature,
                                  json_schema=schema, schema_name="attribute_groups")
            all_groups.extend(_preparse_groups(content))
            contents.append(content)
        valid_ids = {e["global_id"] for e in items}
        groups, actions = repair_groups(key, all_groups, valid_ids, min_size=min_size)
        ok_, errors = validate_groups(key, groups, valid_ids, min_size=min_size)
        return key, len(items), contents, groups, actions, ok_, errors

    ok = api_fail = invalid = repaired = 0
    bar = tqdm(total=len(pending), desc=f"step2 {args.dataset}", unit="bkt") if tqdm else None

    def report(msg, err=False):
        if bar:
            bar.write(msg, file=sys.stderr if err else sys.stdout)
        else:
            print(msg, file=sys.stderr if err else sys.stdout)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, k): k for k in pending}
        for fut in as_completed(futs):
            key = futs[fut]
            try:
                _, n_in, content, groups, actions, valid, errors = fut.result()
            except Exception as e:
                api_fail += 1
                logger.failure(key, e)
                report(f"  ✗ bucket {key}: {type(e).__name__}: {e}", err=True)
            else:
                if actions:
                    repaired += 1
                    logger.repaired(key, actions)
                if not valid:
                    invalid += 1
                    logger.invalid(key, errors)
                    report(f"  ✗ bucket {key} INVALID(after repair): {'; '.join(errors)}", err=True)
                else:
                    _append_record(out_path, {
                        "bucket": key,
                        "n_attributes": n_in,
                        "groups": groups,
                        "content": content,
                        "model": client.model,
                    })
                    ok += 1
                    logger.success(key, n_in, len(groups))
                    if args.verbose:
                        report(f"  ✓ bucket {key:<22} ({n_in} attrs, {len(groups)} groups)")
            if bar:
                bar.update(1)
                bar.set_postfix(ok=ok, api_fail=api_fail, invalid=invalid, repaired=repaired)

    if bar:
        bar.close()
    logger.summary(ok, api_fail, invalid, repaired, len(pending))
    logger.close()
    print(f"[step2.llm] done: {ok} ok, {api_fail} api_fail, {invalid} invalid, "
          f"{repaired} repaired → {out_path}")
    return out_path


def cmd_apply(args):
    pool = _load_pool(args.dataset)
    by_gid = {e["global_id"]: e for e in pool["attributes"]}

    raw_path = llm_raw_path(args.dataset)
    groups_all = []
    for rec in _iter_records(raw_path):
        for g in rec.get("groups", []):
            ids = _group_ids(g)
            if isinstance(ids, list):
                groups_all.append((ids, _group_label(g)))

    seen = set()
    clusters = []
    for ids_raw, label in groups_all:
        ids = [i for i in ids_raw if i in by_gid and i not in seen]
        if len(ids) < 1:
            continue
        seen.update(ids)
        clusters.append((ids, label))
    for gid in by_gid:
        if gid not in seen:
            clusters.append(([gid], None))

    out_attrs = []
    n_merged_groups = 0
    for ids, label in clusters:
        if len(ids) > 1:
            n_merged_groups += 1
        rep = max(ids, key=lambda i: (_total_support(by_gid[i]), -len(by_gid[i]["text"]),
                                      [-ord(ch) for ch in by_gid[i]["text"]]))
        rep_e = by_gid[rep]
        canonical = (normalize_attr(label) or rep_e["text"]) if label else rep_e["text"]
        src = {}
        texts = set()
        for i in ids:
            e = by_gid[i]
            texts.add(e["text"])
            for sc in e["source_classes"]:
                slot = src.setdefault(sc["class_id"], [sc["class_name"], set()])
                slot[1].update(sc["uq_idx"])
        source_classes = [
            OrderedDict([("class_id", cid), ("class_name", v[0]), ("uq_idx", sorted(v[1]))])
            for cid, v in sorted(src.items())
        ]
        out_attrs.append(OrderedDict([
            ("canonical_text", canonical),
            ("bucket", rep_e["bucket"]),
            ("merged_texts", sorted(texts)),
            ("num_classes", len(source_classes)),
            ("num_images", sum(len(sc["uq_idx"]) for sc in source_classes)),
            ("source_classes", source_classes),
        ]))

    folded = OrderedDict()
    for e in out_attrs:
        agg = folded.get(e["canonical_text"])
        if agg is None:
            folded[e["canonical_text"]] = {
                "bucket": e["bucket"], "merged": set(e["merged_texts"]),
                "src": {sc["class_id"]: [sc["class_name"], set(sc["uq_idx"])]
                        for sc in e["source_classes"]},
            }
            continue
        agg["merged"].update(e["merged_texts"])
        for sc in e["source_classes"]:
            slot = agg["src"].setdefault(sc["class_id"], [sc["class_name"], set()])
            slot[1].update(sc["uq_idx"])
    n_canon_collisions = len(out_attrs) - len(folded)
    out_attrs = []
    for canon, agg in folded.items():
        source_classes = [
            OrderedDict([("class_id", cid), ("class_name", v[0]), ("uq_idx", sorted(v[1]))])
            for cid, v in sorted(agg["src"].items())
        ]
        out_attrs.append(OrderedDict([
            ("canonical_text", canon),
            ("bucket", agg["bucket"]),
            ("merged_texts", sorted(agg["merged"])),
            ("num_classes", len(source_classes)),
            ("num_images", sum(len(sc["uq_idx"]) for sc in source_classes)),
            ("source_classes", source_classes),
        ]))

    out_attrs.sort(key=lambda e: (-e["num_images"], e["canonical_text"]))
    for i, e in enumerate(out_attrs):
        e["canonical_id"] = i
        e.move_to_end("canonical_id", last=False)

    payload = OrderedDict([
        ("dataset", args.dataset),
        ("num_attributes_before", pool["num_attributes"]),
        ("num_attributes", len(out_attrs)),
        ("attributes", out_attrs),
    ])
    out_path = global_path(args.dataset)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_inline_int_arrays(json.dumps(payload, ensure_ascii=False, indent=2)))

    before = pool["num_attributes"]
    after = len(out_attrs)
    pct = ((before - after) / before * 100) if before else 0.0
    print("\n" + "=" * 56)
    print(f"  step2 global table V — {args.dataset}")
    print("=" * 56)
    print(f"  pool attrs (before)   : {before}")
    print(f"  global attrs V (after): {after}")
    print(f"  merged away           : {before - after}  ({pct:.1f}% of pool)")
    print(f"  merge groups applied  : {n_merged_groups}")
    print(f"  canonical collisions  : {n_canon_collisions}  (same-name clusters re-folded)")
    print(f"  output                : {out_path}")
    print("=" * 56)
    return out_path


def cmd_all(args):
    cmd_pool(args)
    cmd_llm(args)
    cmd_apply(args)


def main():
    ap = argparse.ArgumentParser(description="Data cleaning step2: inter-class aggregation (bucketing + LLM cross-class dedup)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_pool = sub.add_parser("pool", help="string-level cross-class aggregation + (part,dimension) bucket tagging")
    p_pool.add_argument("--dataset", default="cub")
    p_pool.add_argument("--enable_guard", type=int, default=0,
                        help="=1 and no taxonomy and spec has a vocabulary: normalize head-noun "
                             "bucket keys via part_synonyms (beak/bill -> same bucket); default 0 = plain last-word bucketing")

    p_llm = sub.add_parser("llm", help="send each region bucket to the LLM for cross-class dedup")
    p_llm.add_argument("--dataset", default="cub")
    p_llm.add_argument("--limit", type=int, default=None, help="only process the first N unfinished buckets (smoke test)")
    p_llm.add_argument("--workers", type=int, default=4)
    p_llm.add_argument("--temperature", type=float, default=0.0)
    p_llm.add_argument("--chunk", type=int, default=140,
                       help="entries per piece for large region buckets sent to the LLM (avoids max_tokens truncation)")
    p_llm.add_argument("--verbose", action="store_true")

    p_apply = sub.add_parser("apply", help="produce the global attribute table V from the merge groups")
    p_apply.add_argument("--dataset", default="cub")

    p_all = sub.add_parser("all", help="run pool -> llm -> apply in sequence")
    p_all.add_argument("--dataset", default="cub")
    p_all.add_argument("--limit", type=int, default=None)
    p_all.add_argument("--workers", type=int, default=4)
    p_all.add_argument("--temperature", type=float, default=0.0)
    p_all.add_argument("--enable_guard", type=int, default=0,
                       help="=1 and no taxonomy and spec has a vocabulary: normalize head-noun bucket keys in the pool stage")
    p_all.add_argument("--chunk", type=int, default=140,
                       help="entries per piece for large region buckets sent to the LLM (avoids max_tokens truncation)")
    p_all.add_argument("--verbose", action="store_true")

    args = ap.parse_args()
    {"pool": cmd_pool, "llm": cmd_llm, "apply": cmd_apply, "all": cmd_all}[args.cmd](args)


if __name__ == "__main__":
    main()
