import argparse
import json
import logging
import os
import random
import re
import statistics
import sys
import threading
import time
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from attrs_gen.configs import get_spec
from attrs_gen.configs.base import taxonomy_vocab
from attrs_gen.step0_index_atomize import normalize_attr


def index_path(dataset):
    atomic = os.path.join(REPO_ROOT, "attrs_gen", "out", "step0_atomic", f"{dataset}.json")
    if os.path.exists(atomic):
        return atomic
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step0_index", f"{dataset}.json")


def llm_raw_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step1_llm_raw", f"{dataset}.jsonl")


def llm_log_path(dataset, stamp):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step1_llm_raw", "logs", f"{dataset}_{stamp}.log")


def parsed_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step1_parsed", f"{dataset}.json")


def merged_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "step1_merged", f"{dataset}.json")


def _parent_class(dataset):
    return get_spec(dataset).parent_class


def taxonomy_path(dataset):
    spec_tax = get_spec(dataset).taxonomy
    if spec_tax:
        return spec_tax
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "taxonomy", f"{dataset}.json")


def _load_taxonomy(dataset):
    path = taxonomy_path(dataset)
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"taxonomy not found: {path} (the step1 prompt depends on it; provide one for this dataset)")
    with open(path, encoding="utf-8") as f:
        return json.dumps(json.load(f), ensure_ascii=False, indent=2)


MERGE_PROMPT = '''You are deduplicating atomic visual attributes for the class "{parent_class}".
Each input is "[id] text". Group ids that describe the SAME visual feature.

TARGET
After merging, a class should retain ~30 canonical attributes.
When unsure about REGION equivalence → MERGE.
When unsure about VALUE equivalence → DO NOT MERGE.

TAXONOMY (authoritative reference):
{taxonomy}

A group is VALID only if every pair (i, j) in it satisfies ALL of:

(A) SAME REGION
    - Anatomically equivalent per taxonomy.part_equivalences (terms in the same
      bucket are the same region).
    - OR a sub-region absorbed into its parent per
      taxonomy.sub_region_rules.absorb_into_parent_when_same_value.
    - Terms listed in taxonomy.sub_region_rules.always_keep_separate_from_parent
      are NEVER merged with their parent region.

(B) SAME DIMENSION (color / shape / pattern / texture / size)
    Never cross dimensions. Modifiers like "dark", "pale", "rich" still count as color.

(C) SAME VALUE
    - Color: terms in the same taxonomy.color_families bucket MAY merge;
      terms in different buckets NEVER merge.
    - Shape: terms in the same taxonomy.shape_synonyms row MAY merge;
      any pair listed in taxonomy.shape_opposites NEVER merges.
    - Pattern: same rule with taxonomy.pattern_synonyms / pattern_opposites.

VERIFICATION (do this silently for EVERY pair (i, j) in a candidate group before emitting it)
1. REGION — map each term to its taxonomy.part_equivalences bucket. If the two terms fall in
   DIFFERENT buckets the group is INVALID, UNLESS one is a sub-region absorbed into the other per
   sub_region_rules.absorb_into_parent_when_same_value. e.g. tail vs body, head vs face, back vs
   wing, throat vs breast are DIFFERENT buckets → NEVER merge.
2. DIMENSION — both terms must be the SAME dimension. Never merge color with shape/pattern/texture.
3. VALUE — for color, map each term to its taxonomy.color_families bucket; terms in DIFFERENT
   families NEVER merge (e.g. brown vs gray, black vs white). For shape/pattern, any
   taxonomy.*_opposites pair NEVER merges.
The constraint must hold for ALL PAIRS, not just adjacent ones. If ANY pair fails (A), (B), or (C),
do NOT emit the group — leave those ids ungrouped (kept as singletons). When unsure about REGION →
MERGE; when unsure about VALUE → DO NOT MERGE.

NEVER-MERGE (concrete): "dark brown tail" + "dark gray body" (part AND color differ);
"white head" + "white face" (different regions); "mottled back" + "mottled wing" (different regions).

OUTPUT — JSON only:
{{"groups": [[<id>, <id>, ...], [<id>, ...], ...]}}
- Groups need ≥2 ids; singletons are omitted (kept implicitly).
- Each id appears in at most one group.

INPUT (list of "[id] text"):
{attr_list}
'''

MERGE_SCHEMA = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {"type": "array", "items": {"type": "integer"}},
        },
    },
    "required": ["groups"],
    "additionalProperties": False,
}

MERGE_SCHEMA_CANON = {
    "type": "object",
    "properties": {
        "groups": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "ids": {"type": "array", "items": {"type": "integer"}},
                    "canonical_text": {"type": "string"},
                },
                "required": ["ids", "canonical_text"],
                "additionalProperties": False,
            },
        },
    },
    "required": ["groups"],
    "additionalProperties": False,
}


def _group_ids(g):
    return g["ids"] if isinstance(g, dict) else g


def _group_label(g):
    return g.get("canonical_text") if isinstance(g, dict) else None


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


class TruncationError(RuntimeError):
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
            raise RuntimeError("OPENAI_LLM_MODEL not set (set it in .env).")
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

    def chat(self, prompt, temperature=0.0, max_tokens=4096,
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
                choice = resp.choices[0]
                if choice.finish_reason == "length":
                    raise TruncationError(
                        f"output truncated (finish_reason=length, max_tokens={max_tokens})")
                return choice.message.content or ""
            except TruncationError:
                raise
            except Exception as e:
                if self._is_fatal(e):
                    raise FatalLLMError(
                        f"LLM fatal error ({type(e).__name__} "
                        f"status={getattr(e, 'status_code', None)}, stopping run): {e}") from e
                last_err = e
                if attempt < self.max_retries - 1:
                    time.sleep(self.backoff * (2 ** attempt))
        raise RuntimeError(f"LLM call failed (retried {self.max_retries} times): {last_err}") from last_err


class RunLogger:
    def __init__(self, dataset, to_console=False):
        self.dataset = dataset
        self.stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = llm_log_path(dataset, self.stamp)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

        logger = logging.getLogger(f"step1.intra_class.{dataset}.{self.stamp}")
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
        if to_console:
            ch = logging.StreamHandler()
            ch.setFormatter(fmt)
            logger.addHandler(ch)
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

    def success(self, class_id, class_name, n_groups):
        self._log.info("OK      class=%s name='%s' groups=%d", class_id, class_name, n_groups)

    def failure(self, class_id, class_name, error):
        self._log.error("FAIL    class=%s name='%s' error=%s: %s",
                         class_id, class_name, type(error).__name__, error)

    def repaired(self, class_id, class_name, actions):
        self._log.warning("REPAIR  class=%s name='%s' changes=%d",
                          class_id, class_name, len(actions))
        for a in actions:
            self._log.warning("          - %s", a)

    def invalid(self, class_id, class_name, errors):
        self._log.error("INVALID class=%s name='%s' reasons=%d",
                         class_id, class_name, len(errors))
        for reason in errors:
            self._log.error("          - %s", reason)

    def summary(self, ok, api_fail, invalid, total_records, repaired=0):
        self._log.info("-" * 64)
        self._log.info("RUN END  ok=%d api_fail=%d invalid=%d repaired=%d total_records=%d",
                       ok, api_fail, invalid, repaired, total_records)
        self._log.info("=" * 64)

    def close(self):
        for h in list(self._log.handlers):
            h.close()
            self._log.removeHandler(h)


def validate_groups(class_id, groups, valid_ids, min_size=2):
    errors = []
    if not isinstance(groups, list):
        return False, [f"class {class_id}: groups is not a list (got {type(groups).__name__})"]

    valid = set(valid_ids)
    id_groups = {}

    for gi, group in enumerate(groups):
        ids = _group_ids(group)
        if not isinstance(ids, list):
            errors.append(f"group[{gi}] ids is not a list (got {type(ids).__name__})")
            continue
        non_int = [x for x in ids if not isinstance(x, int) or isinstance(x, bool)]
        if non_int:
            errors.append(f"group[{gi}] contains non-integer ids: {non_int}")
        if len(set(ids)) < min_size:
            errors.append(f"group[{gi}] member count < {min_size}: {ids}")
        for x in ids:
            id_groups.setdefault(x, []).append(gi)

    int_ids = [x for x in id_groups if isinstance(x, int) and not isinstance(x, bool)]
    out_of_class = sorted(x for x in int_ids if x not in valid)
    if out_of_class:
        errors.append(f"ids not belonging to this class: {out_of_class}")

    def _fmt(gi):
        return f"group[{gi}]={groups[gi]}"

    for x in sorted(id_groups, key=lambda k: (not isinstance(k, int),
                                              k if isinstance(k, int) else str(k))):
        gis = id_groups[x]
        if len(gis) <= 1:
            continue
        distinct = sorted(set(gis))
        if len(distinct) >= 2:
            involved = "  ".join(_fmt(i) for i in distinct)
            errors.append(f"id {x} duplicated across {len(distinct)} groups: {involved}")
        else:
            errors.append(f"id {x} duplicated within a group: {_fmt(distinct[0])}")

    return (len(errors) == 0), errors


def repair_groups(class_id, groups, valid_ids, min_size=2):
    if not isinstance(groups, list):
        return [], [f"class {class_id}: groups is not a list (got {type(groups).__name__}), dropping all"]

    valid = set(valid_ids)
    repaired = []
    seen = set()
    actions = []

    for gi, group in enumerate(groups):
        ids = _group_ids(group)
        if not isinstance(ids, list):
            actions.append(f"group[{gi}] ids not a list, dropping: {group!r}")
            continue
        kept = []
        for x in ids:
            if not isinstance(x, int) or isinstance(x, bool):
                actions.append(f"group[{gi}] dropping non-integer id: {x!r}")
            elif x not in valid:
                actions.append(f"group[{gi}] dropping out-of-range id (not in this class): {x}")
            elif x in kept:
                actions.append(f"group[{gi}] removing within-group duplicate id: {x}")
            elif x in seen:
                actions.append(f"id {x} duplicated across groups: kept in earlier group, removed from group[{gi}]")
            else:
                kept.append(x)
        if len(kept) < min_size:
            if kept:
                actions.append(f"group[{gi}] has < {min_size} members after repair, dropping whole group: {kept}")
            continue
        seen.update(kept)
        if isinstance(group, dict):
            repaired.append({"ids": kept, "canonical_text": group.get("canonical_text", "")})
        else:
            repaired.append(kept)

    return repaired, actions


def _depluralize(w, irregular_plural):
    if w in irregular_plural:
        return irregular_plural[w]
    if len(w) > 3 and w.endswith("s") and w[-2:] not in ("ss", "us", "is", "as", "os"):
        return w[:-1]
    return w


def _head_key(text, part_synonyms, irregular_plural):
    toks = text.lower().replace("-", " ").split()
    if not toks:
        return text.lower()
    w = _depluralize(toks[-1], irregular_plural)
    return part_synonyms.get(w, w)


def headnoun_guard(class_id, groups, id2attr, part_synonyms, irregular_plural):
    out, actions = [], []
    for gi, group in enumerate(groups):
        parts = OrderedDict()
        for x in group:
            parts.setdefault(
                _head_key(id2attr.get(x, ""), part_synonyms, irregular_plural),
                []).append(x)
        if len(parts) == 1:
            out.append(group)
            continue
        kept = [sub for sub in parts.values() if len(sub) >= 2]
        n_singleton = sum(len(sub) for sub in parts.values() if len(sub) < 2)
        texts = " | ".join(id2attr.get(x, f"?{x}") for x in group)
        actions.append(
            f"group[{gi}] inconsistent region, split by last word ({texts}) -> kept {len(kept)} groups, "
            f"{n_singleton} degraded to singletons")
        out.extend(kept)
    return out, actions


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
    return re.sub(
        r"\[[\d,\s]+\]",
        lambda m: "[" + ", ".join(re.findall(r"\d+", m.group(0))) + "]",
        text,
    )


def _attr_stats(counts):
    if not counts:
        return OrderedDict([("avg", 0.0), ("min", 0), ("max", 0), ("std", 0.0)])
    return OrderedDict([
        ("avg", round(statistics.fmean(counts), 2)),
        ("min", min(counts)),
        ("max", max(counts)),
        ("std", round(statistics.pstdev(counts), 2)),
    ])


def _load_index(dataset):
    src = index_path(dataset)
    if not os.path.exists(src):
        raise FileNotFoundError(f"step0 index not found: {src} (run attrs_gen.step0_index_atomize index/atomize first)")
    print(f"[step1] reading index: {os.path.relpath(src, REPO_ROOT)}")
    with open(src, encoding="utf-8") as f:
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
    index = _load_index(args.dataset)
    parent_class = _parent_class(args.dataset)
    prompt_tmpl = get_spec(args.dataset).prompts.get("merge", MERGE_PROMPT)
    taxonomy = _load_taxonomy(args.dataset) if "{taxonomy}" in prompt_tmpl else ""
    use_canonical = "canonical_text" in prompt_tmpl
    schema = MERGE_SCHEMA_CANON if use_canonical else MERGE_SCHEMA
    min_size = 1 if use_canonical else 2
    vocab = taxonomy_vocab(taxonomy_path(args.dataset))
    has_taxonomy = os.path.exists(taxonomy_path(args.dataset))
    spec_guard = get_spec(args.dataset).headnoun_guard
    guard_cfg = (spec_guard if (args.enable_guard and spec_guard and not has_taxonomy
                                and not use_canonical) else None)
    out_path = llm_raw_path(args.dataset)
    done = {r["class_id"] for r in _iter_records(out_path) if "class_id" in r}

    pending = [c for c in index["classes"] if c["class_id"] not in done]
    if args.limit is not None:
        pending = pending[:args.limit]

    print(f"[step1.llm] {args.dataset}: {len(index['classes'])} classes, "
          f"{len(done)} done, {len(pending)} to do | parent_class={parent_class!r} "
          f"| structured_output=True | headnoun_guard={'on' if guard_cfg else 'off'}")
    if not pending:
        print("[step1.llm] nothing to do.")
        return out_path

    client = LLMClient()
    print(f"[step1.llm] model={client.model}")

    logger = RunLogger(args.dataset)
    logger.config(dataset=args.dataset, model=client.model, parent_class=parent_class,
                  workers=args.workers, temperature=args.temperature,
                  already_done=len(done), todo=len(pending), output=out_path)
    print(f"[step1.llm] log → {logger.path}")

    prompt_lock = threading.Lock()
    prompt_logged = {"done": False}

    def render_prompt(cname, attributes):
        attr_list = "\n".join(f'[{a["id"]}] {a["attr"]}' for a in attributes)
        return prompt_tmpl.format(class_name=cname, parent_class=parent_class,
                                  taxonomy=taxonomy, attr_list=attr_list, **vocab)

    def work(cls):
        cid, cname = cls["class_id"], cls["class_name"]
        attrs = cls["attributes"]
        prompt = render_prompt(cname, attrs)
        with prompt_lock:
            if not prompt_logged["done"]:
                prompt_logged["done"] = True
                logger.first_prompt(cid, cname, prompt)
        content = client.chat(prompt, temperature=args.temperature, max_tokens=16384,
                              json_schema=schema, schema_name="attribute_groups")
        contents = [content]
        all_groups = _preparse_groups(content)
        valid_ids = {a["id"] for a in attrs}
        groups, repair_actions = repair_groups(cid, all_groups, valid_ids, min_size=min_size)
        guard_actions = []
        if guard_cfg:
            id2attr = {a["id"]: a["attr"] for a in attrs}
            groups, guard_actions = headnoun_guard(
                cid, groups, id2attr,
                guard_cfg.get("part_synonyms", {}), guard_cfg.get("irregular_plural", {}))
        ok_, errors = validate_groups(cid, groups, valid_ids, min_size=min_size)
        return cls, contents, groups, repair_actions + guard_actions, ok_, errors

    ok = api_fail = invalid = repaired = 0
    bar = tqdm(total=len(pending), desc=f"LLM {args.dataset}", unit="cls") if tqdm else None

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
                _, contents, groups, repair_actions, valid, errors = fut.result()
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
                if repair_actions:
                    repaired += 1
                    logger.repaired(cid, cname, repair_actions)
                if not valid:
                    invalid += 1
                    logger.invalid(cid, cname, errors)
                    report(f"  ✗ class {cid} {cname} INVALID(after repair): "
                           f"{'; '.join(errors)}", err=True)
                else:
                    _append_record(out_path, {
                        "class_id": cid,
                        "class_name": cname,
                        "num_attributes": cls["num_attributes"],
                        "content": contents,
                        "groups": groups,
                        "model": client.model,
                        "structured_output": True,
                        "temperature": args.temperature,
                    })
                    ok += 1
                    logger.success(cid, cname, len(groups))
                    if args.verbose:
                        report(f"  ✓ class {cid:>4} {cname:<26} "
                               f"({cls['num_attributes']} attrs, {len(groups)} groups)")
            if bar:
                bar.update(1)
                bar.set_postfix(ok=ok, api_fail=api_fail, invalid=invalid, repaired=repaired)
            elif (ok + api_fail + invalid) % 25 == 0 or (ok + api_fail + invalid) == len(pending):
                print(f"[step1.llm] {ok + api_fail + invalid}/{len(pending)} "
                      f"ok={ok} api_fail={api_fail} invalid={invalid} repaired={repaired}")

    if bar:
        bar.close()
    logger.summary(ok=ok, api_fail=api_fail, invalid=invalid,
                   repaired=repaired, total_records=len(done) + ok)
    logger.close()
    print(f"[step1.llm] done: {ok} ok, {api_fail} api_fail, "
          f"{invalid} invalid, {repaired} repaired → {out_path}")
    return out_path


def cmd_parse(args):
    raw_path = llm_raw_path(args.dataset)
    if not os.path.exists(raw_path):
        raise FileNotFoundError(f"LLM raw not found: {raw_path} (run step1 llm first)")
    index = _load_index(args.dataset)
    id2text_by_class = {
        c["class_id"]: {a["id"]: a["attr"] for a in c["attributes"]}
        for c in index["classes"]
    }

    classes = []
    for rec in _iter_records(raw_path):
        id2text = id2text_by_class.get(rec["class_id"], {})
        groups = rec.get("groups")
        if not isinstance(groups, list):
            groups = []
        groups_with_text = []
        for group in groups:
            ids = _group_ids(group)
            if not isinstance(ids, list):
                continue
            row = OrderedDict((str(i), id2text.get(i)) for i in ids)
            label = _group_label(group)
            if label is not None:
                row["__canonical__"] = label
            groups_with_text.append(row)
        classes.append(OrderedDict([
            ("class_id", rec["class_id"]),
            ("class_name", rec.get("class_name", "")),
            ("groups", groups),
            ("groups_with_text", groups_with_text),
        ]))
    classes.sort(key=lambda c: c["class_id"])

    payload = OrderedDict([
        ("dataset", args.dataset),
        ("num_classes", len(classes)),
        ("classes", classes),
    ])

    out_path = parsed_path(args.dataset)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_inline_int_arrays(json.dumps(payload, ensure_ascii=False, indent=2)))

    total_groups = sum(len(c["groups"]) for c in classes)
    print(f"[step1.parse] {args.dataset}: {len(classes)} classes, "
          f"{total_groups} groups parsed → {out_path}")
    return out_path


def merge_class(inv_class, groups, rng):
    by_id = {a["id"]: a for a in inv_class["attributes"]}
    grouped = set()
    out = []
    for group in groups:
        ids = [i for i in _group_ids(group) if i in by_id]
        if not ids:
            continue
        union = set()
        for i in ids:
            union |= set(by_id[i]["uq_idx"])
        label = _group_label(group)
        if label:
            attr = normalize_attr(label) or by_id[rng.choice(ids)]["attr"]
            rep_id = min(ids)
        else:
            if len(ids) < 2:
                continue
            rep_id = rng.choice(ids)
            attr = by_id[rep_id]["attr"]
        grouped.update(ids)
        out.append(OrderedDict([("id", rep_id), ("attr", attr), ("uq_idx", sorted(union))]))

    for a in inv_class["attributes"]:
        if a["id"] not in grouped:
            out.append(OrderedDict([("id", a["id"]), ("attr", a["attr"]), ("uq_idx", a["uq_idx"])]))
    out.sort(key=lambda a: (-len(a["uq_idx"]), a["attr"]))
    return out


def cmd_merge(args):
    inv = _load_index(args.dataset)
    par_path = parsed_path(args.dataset)
    if not os.path.exists(par_path):
        raise FileNotFoundError(f"parse result not found: {par_path} (run step1 parse first)")
    with open(par_path, encoding="utf-8") as f:
        parsed = json.load(f)

    groups_by_class = {c["class_id"]: c.get("groups", []) for c in parsed["classes"]}
    rng = random.Random(args.seed)

    out_classes = []
    img_seen = set()
    n_rows_total = 0
    per_class_attrs = []
    for inv_class in inv["classes"]:
        cid = inv_class["class_id"]
        attrs = merge_class(inv_class, groups_by_class.get(cid, []), rng)
        uq_in_class = set()
        for a in attrs:
            uq_in_class.update(a["uq_idx"])
        img_seen |= uq_in_class
        n_rows_total += len(attrs)
        per_class_attrs.append(len(attrs))
        out_classes.append(OrderedDict([
            ("class_id", cid),
            ("class_name", inv_class["class_name"]),
            ("num_images", len(uq_in_class)),
            ("num_attributes", len(attrs)),
            ("attributes", attrs),
        ]))

    payload = OrderedDict([
        ("dataset", args.dataset),
        ("num_classes", len(out_classes)),
        ("num_images", len(img_seen)),
        ("num_attribute_rows_before", inv["num_attribute_rows"]),
        ("num_attribute_rows", n_rows_total),
        ("attrs_per_class", _attr_stats(per_class_attrs)),
        ("classes", out_classes),
    ])

    out_path = merged_path(args.dataset)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(_inline_int_arrays(json.dumps(payload, ensure_ascii=False, indent=2)))

    rows_before = inv["num_attribute_rows"]
    merged_away = rows_before - n_rows_total
    pct = (merged_away / rows_before * 100) if rows_before else 0.0
    n_groups = sum(len(g) for g in groups_by_class.values())
    st = payload["attrs_per_class"]
    print("\n" + "=" * 56)
    print(f"  step1 merged attributes summary — {args.dataset}  (seed={args.seed})")
    print("=" * 56)
    print(f"  classes               : {payload['num_classes']}")
    print(f"  groups applied        : {n_groups}")
    print(f"  attr rows (before)    : {rows_before}")
    print(f"  attr rows (after)     : {n_rows_total}")
    print(f"  merged away           : {merged_away}  ({pct:.1f}% of before)")
    print(f"  attrs / class         : avg={st['avg']} min={st['min']} "
          f"max={st['max']} std={st['std']}")
    print(f"  output                : {out_path}")
    print("=" * 56)
    return out_path


def cmd_all(args):
    cmd_llm(args)
    cmd_parse(args)
    cmd_merge(args)


def main():
    ap = argparse.ArgumentParser(description="Data cleaning step1: intra-class attribute semantic deduplication (LLM + deterministic backstop)")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def add_common(p):
        p.add_argument("--dataset", default="cub")

    p_llm = sub.add_parser("llm", help="call the LLM per class to merge, write raw")
    add_common(p_llm)
    p_llm.add_argument("--limit", type=int, default=None, help="only run the first N unfinished classes (smoke test)")
    p_llm.add_argument("--workers", type=int, default=4, help="concurrency (the client is thread-safe)")
    p_llm.add_argument("--temperature", type=float, default=0.0)
    p_llm.add_argument("--merge-chunk", type=int, default=150,
                       help="lines per batch sent to the LLM after part-bucketing (avoids output truncation on large classes)")
    p_llm.add_argument("--enable_guard", type=int, default=0,
                       help="=1 enables the head-noun guard (also requires no taxonomy and a spec vocabulary); "
                            "default 0=off")
    p_llm.add_argument("--verbose", action="store_true", help="print each successful item")

    p_parse = sub.add_parser("parse", help="map group ids back to attribute text")
    add_common(p_parse)

    p_merge = sub.add_parser("merge", help="merge the index by groups (union uq_idx)")
    add_common(p_merge)
    p_merge.add_argument("--seed", type=int, default=42, help="seed for random representative attribute selection (reproducible)")

    p_all = sub.add_parser("all", help="run llm -> parse -> merge in sequence")
    add_common(p_all)
    p_all.add_argument("--limit", type=int, default=None)
    p_all.add_argument("--workers", type=int, default=4)
    p_all.add_argument("--temperature", type=float, default=0.0)
    p_all.add_argument("--merge-chunk", type=int, default=150,
                       help="lines per batch sent to the LLM after part-bucketing")
    p_all.add_argument("--enable_guard", type=int, default=0,
                       help="=1 enables the head-noun guard (also requires no taxonomy and a spec vocabulary); default 0=off")
    p_all.add_argument("--verbose", action="store_true")
    p_all.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    {"llm": cmd_llm, "parse": cmd_parse, "merge": cmd_merge, "all": cmd_all}[args.cmd](args)


if __name__ == "__main__":
    main()
