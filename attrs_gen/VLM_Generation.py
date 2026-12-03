import argparse
import base64
import hashlib
import io
import json
import logging
import mimetypes
import os
import re
import statistics
import sys
import threading
import time
import unicodedata
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime

try:
    from tqdm import tqdm
except ImportError:
    tqdm = None

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

from attrs_gen.configs import get_spec
from attrs_gen.configs.base import load_dotenv_once


ATTRIBUTES_PROMPT = """
You are looking at a photo of a {class_name}, a type of {parent_class}.

List exactly {n_attrs} visible features of THIS photo that distinguish it from
other {parent_class}. Cover these dimensions roughly evenly (≥1 each where
present): color, body part, shape, texture, pattern/marking. If a
dimension is absent, give its line to a more distinctive one — never pad.

Each line = ONE part + ONE concrete attribute value, prefixed with "- ".
It must still read correctly if you delete the dimension noun.
  GOOD: "- yellow head"   "- pointed beak"   "- white wing patch"
  BAD:  "- pointed beak shape"     (redundant dimension noun)
  BAD:  "- streamlined body with curved tail"  (two attributes)
  BAD:  "- bright red breast"      (intensity word)
  BAD:  "- visible leg structure"  (no real value)
  BAD:  "- no crest"               (negation)

Rules:
- One part, one value per line. No "and"/"with"/commas joining properties.
  Multi-word values are fine if single ("dark brown", "white wing bar").
- Concrete values only — no bare dimension nouns, no "visible X".
- No intensity words (bright, glossy, sharp), no part-to-part relations
  (contrast, transition), no negations, no function/behavior.
- Permanent physical traits only. No background, no lighting, no pose, no habitat.
- Do not name the category. Skip occluded parts.
"""


def vlm_raw_path(dataset):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "vlm_raw", f"{dataset}.jsonl")


def vlm_log_path(dataset, stamp):
    return os.path.join(REPO_ROOT, "attrs_gen", "out", "vlm_raw", "logs", f"{dataset}_{stamp}.log")


def _image_to_data_uri(image, compress_over_bytes=None, max_side=1280):
    if hasattr(image, "save") and hasattr(image, "mode"):
        if image.mode != "RGB":
            image = image.convert("RGB")
        w, h = image.size
        if max(w, h) > max_side:
            s = max_side / float(max(w, h))
            image = image.resize((max(1, int(w * s)), max(1, int(h * s))))
        buf = io.BytesIO()
        image.save(buf, format="JPEG", quality=90)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")
        return f"data:image/jpeg;base64,{b64}"

    if not isinstance(image, str):
        raise TypeError(f"image must be a PIL.Image or str, got {type(image).__name__}")

    if image.startswith(("http://", "https://", "data:")):
        return image

    if not os.path.isfile(image):
        raise FileNotFoundError(f"local image does not exist: {image}")
    if compress_over_bytes is not None and os.path.getsize(image) > compress_over_bytes:
        from PIL import Image
        with Image.open(image) as img:
            return _image_to_data_uri(img, max_side=max_side)
    mime, _ = mimetypes.guess_type(image)
    if not mime or not mime.startswith("image/"):
        mime = "image/jpeg"
    with open(image, "rb") as f:
        b64 = base64.b64encode(f.read()).decode("ascii")
    return f"data:{mime};base64,{b64}"


class FatalVLMError(RuntimeError):
    pass


class VLMClient:
    def __init__(self, model=None, base_url=None, api_key=None,
                 max_retries=5, backoff=2.0, timeout=120.0,
                 compress_over_bytes=None, max_side=1280):
        load_dotenv_once()
        try:
            from openai import OpenAI
        except ImportError as e:
            raise RuntimeError(
                "openai SDK not installed. Run `pip install 'openai>=1.0'`."
            ) from e

        self.provider = "hf"
        self.model = model or os.environ.get("HF_VLM_MODEL")
        base_url = base_url or os.environ.get("HF_BASE_URL")
        api_key = api_key or os.environ.get("HF_ACCESS_TOKEN")
        if not api_key:
            raise RuntimeError("HF_ACCESS_TOKEN not found. Set it in .env (see .env.template).")

        self.client = OpenAI(api_key=api_key, base_url=base_url, timeout=timeout)
        self.max_retries = max(1, int(max_retries))
        self.backoff = float(backoff)
        self.compress_over_bytes = compress_over_bytes
        self.max_side = max_side

    @staticmethod
    def _is_fatal(e):
        return getattr(e, "status_code", None) in (401, 402, 403, 404)

    def caption(self, image, prompt, temperature=0.0, max_tokens=512,
                json_schema=None, schema_name="grounding"):
        data_uri = _image_to_data_uri(
            image, compress_over_bytes=self.compress_over_bytes, max_side=self.max_side)
        messages = [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": data_uri}},
                {"type": "text", "text": prompt},
            ],
        }]
        kwargs = dict(model=self.model, messages=messages,
                      temperature=temperature, max_tokens=max_tokens)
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
                return resp.choices[0].message.content or ""
            except Exception as e:
                if self._is_fatal(e):
                    raise FatalVLMError(
                        f"VLM fatal error ({type(e).__name__} "
                        f"status={getattr(e, 'status_code', None)}, stopping): {e}"
                    ) from e
                sc = getattr(e, "status_code", None)
                if sc is not None and sc != 429 and 400 <= sc < 500:
                    raise RuntimeError(
                        f"VLM per-image error (status={sc}, skipping): {e}") from e
                last_err = e
                if attempt < self.max_retries - 1:
                    time.sleep(self.backoff * (2 ** attempt))
        raise RuntimeError(
            f"VLM call failed (after {self.max_retries} retries): {last_err}"
        ) from last_err


_BULLET_CHARS = "-•*–—"
_NUM_PREFIX = re.compile(r"^\s*\d+[.)]\s+")


def _has_non_latin_letter(text):
    for c in text:
        if ord(c) <= 127 or not unicodedata.category(c).startswith("L"):
            continue
        try:
            if "LATIN" not in unicodedata.name(c):
                return True
        except ValueError:
            return True
    return False


def _is_non_latin_letter(c):
    if ord(c) <= 127 or not unicodedata.category(c).startswith("L"):
        return False
    try:
        return "LATIN" not in unicodedata.name(c)
    except ValueError:
        return True


def _salvage_non_latin(raw):
    out_lines = []
    for line in (raw or "").splitlines():
        cleaned = "".join(" " if _is_non_latin_letter(c) else c for c in line)
        out_lines.append(re.sub(r"[ \t]{2,}", " ", cleaned).rstrip())
    return "\n".join(out_lines)


def parse_attrs(text):
    attrs = []
    for line in (text or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped[0] in _BULLET_CHARS:
            item = stripped[1:].strip()
        elif _NUM_PREFIX.match(line):
            item = _NUM_PREFIX.sub("", line).strip()
        else:
            continue
        if item:
            attrs.append(item)
    return attrs


def build_record(uq_idx, class_id, class_name, filepath, raw):
    return {
        "uq_idx": int(uq_idx),
        "class_id": int(class_id),
        "class_name": class_name,
        "filepath": filepath,
        "attrs": parse_attrs(raw),
        "raw": raw,
    }


def append_record(path, record):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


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


def load_done_uq_idxs(path):
    return {r["uq_idx"] for r in iter_records(path) if "uq_idx" in r}


class RunLogger:
    def __init__(self, dataset, to_console=False):
        self.dataset = dataset
        self.stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.path = vlm_log_path(dataset, self.stamp)
        os.makedirs(os.path.dirname(self.path), exist_ok=True)

        logger = logging.getLogger(f"vlm_generation.{dataset}.{self.stamp}")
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

    def first_prompt(self, class_name, parent_class, prompt):
        self._log.info("FIRST-CALL PROMPT (substituted; verify field injection)")
        self._log.info("  class_name='%s'  parent_class='%s'", class_name, parent_class)
        self._log.info("----- PROMPT BEGIN -----\n%s\n----- PROMPT END -----", prompt)

    def line(self, msg):
        self._log.info(msg)

    def success(self, uq_idx, class_name, n_attrs):
        self._log.info("OK   uq=%s class='%s' attrs=%d", uq_idx, class_name, n_attrs)

    def failure(self, uq_idx, class_name, error):
        self._log.error("FAIL uq=%s class='%s' error=%s: %s",
                        uq_idx, class_name, type(error).__name__, error)

    def summary(self, ok, fail, total_records):
        self._log.info("-" * 64)
        self._log.info("RUN END  ok=%d fail=%d total_records=%d", ok, fail, total_records)
        self._log.info("=" * 64)

    def close(self):
        for h in list(self._log.handlers):
            h.close()
            self._log.removeHandler(h)


_VLM_KEY_ENV = "HF_ACCESS_TOKEN"


def _build_vlm_clients(args):
    compress_over = 2 * 1024 * 1024 if args.enable_compress else None
    keys = []
    base = os.environ.get(_VLM_KEY_ENV)
    if base:
        keys.append(base)
    i = 1
    while True:
        k = os.environ.get(f"{_VLM_KEY_ENV}_{i}")
        if not k:
            break
        keys.append(k)
        i += 1
    keys = list(dict.fromkeys(keys))
    if not keys:
        return [VLMClient(model=args.model,
                          compress_over_bytes=compress_over, max_side=1280)]
    return [VLMClient(model=args.model, api_key=k,
                      compress_over_bytes=compress_over, max_side=1280) for k in keys]


def generate(args):
    load_dotenv_once()
    spec = get_spec(args.dataset)
    reader = spec.reader_cls()
    parent_class = spec.parent_class
    prompt_tmpl = spec.prompts.get("vlm", ATTRIBUTES_PROMPT)
    n_attrs = spec.n_attrs
    out = args.out or vlm_raw_path(args.dataset)
    done = load_done_uq_idxs(out)

    todo = []
    for item in reader.iter_items():
        if item["uq_idx"] in done:
            continue
        todo.append(item)
        if args.limit is not None and len(todo) >= args.limit:
            break

    clients = _build_vlm_clients(args)
    client0 = clients[0]
    prompt_md5 = hashlib.md5(prompt_tmpl.encode("utf-8")).hexdigest()[:12]

    logger = RunLogger(args.dataset)
    logger.config(
        dataset=args.dataset, provider=client0.provider, model=client0.model,
        parent_class=parent_class, prompt_md5=prompt_md5, workers=args.workers,
        num_tokens=len(clients),
        temperature=args.temperature, max_tokens=args.max_tokens, limit=args.limit,
        already_done=len(done), todo=len(todo), output=out,
    )

    print(f"[VLM_Generation] dataset={args.dataset} provider={client0.provider} "
          f"model={client0.model} parent_class={parent_class!r} tokens={len(clients)}")
    print(f"[VLM_Generation] todo={len(todo)}  (done={len(done)})  workers={args.workers}")
    print(f"[VLM_Generation] → {out}")
    print(f"[VLM_Generation] log → {logger.path}")
    if not todo:
        print("[VLM_Generation] nothing to run (all completed).")
        logger.summary(ok=0, fail=0, total_records=len(done))
        logger.close()
        return

    write_lock = threading.Lock()
    prompt_lock = threading.Lock()
    prompt_logged = {"done": False}

    def work(item, client):
        prompt = prompt_tmpl.format(
            class_name=item["class_name"], parent_class=parent_class, n_attrs=n_attrs)
        with prompt_lock:
            if not prompt_logged["done"]:
                prompt_logged["done"] = True
                logger.first_prompt(item["class_name"], parent_class, prompt)
        last_reason = None
        attempts = 1 if args.disable_validation else max(1, args.content_retries)
        for _ in range(attempts):
            raw = client.caption(item["image_path"], prompt,
                                 temperature=args.temperature, max_tokens=args.max_tokens)
            if args.disable_validation:
                return item, raw
            attrs = parse_attrs(raw)
            if not attrs:
                last_reason = "empty attributes"
                continue
            non_en = [a for a in attrs if _has_non_latin_letter(a)]
            if non_en:
                last_reason = f"contains non-English {non_en[:3]}"
                continue
            return item, raw
        if args.salvage_non_english and last_reason and last_reason.startswith("contains non-English"):
            salvaged = _salvage_non_latin(raw)
            sal_attrs = parse_attrs(salvaged)
            if sal_attrs and not any(_has_non_latin_letter(a) for a in sal_attrs):
                return item, salvaged
        raise RuntimeError(f"content validation failed ({last_reason}), retried {args.content_retries} times")

    ok = fail = 0
    bar = tqdm(total=len(todo), desc=f"VLM {args.dataset}", unit="img") if tqdm else None

    def report(msg, err=False):
        if bar:
            bar.write(msg, file=sys.stderr if err else sys.stdout)
        else:
            print(msg, file=sys.stderr if err else sys.stdout)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(work, it, clients[k % len(clients)]): it
                for k, it in enumerate(todo)}
        for fut in as_completed(futs):
            it = futs[fut]
            try:
                item, raw = fut.result()
            except FatalVLMError as e:
                report(f"  ⛔ fatal error, stopping this run: {e}", err=True)
                logger.failure(it["uq_idx"], it["class_name"], e)
                for f in futs:
                    f.cancel()
                break
            except Exception as e:
                fail += 1
                logger.failure(it["uq_idx"], it["class_name"], e)
                report(f"  ✗ uq={it['uq_idx']:>5} {it['class_name']}: "
                       f"{type(e).__name__}: {e}", err=True)
            else:
                rec = build_record(item["uq_idx"], item["class_id"],
                                   item["class_name"], item["filepath"], raw)
                with write_lock:
                    append_record(out, rec)
                ok += 1
                logger.success(item["uq_idx"], item["class_name"], len(rec["attrs"]))
                if args.verbose:
                    report(f"  ✓ uq={item['uq_idx']:>5} {item['class_name']:<26} "
                           f"attrs={len(rec['attrs'])}")
            if bar:
                bar.update(1)
                bar.set_postfix(ok=ok, fail=fail)
            elif (ok + fail) % 25 == 0 or (ok + fail) == len(todo):
                print(f"[VLM_Generation] {ok + fail}/{len(todo)} ok={ok} fail={fail}")

    if bar:
        bar.close()
    logger.summary(ok=ok, fail=fail, total_records=len(done) + ok)
    logger.close()
    print(f"[VLM_Generation] done: ok={ok} fail={fail}  total_records≈{len(done) + ok}")


def summarize(args):
    path = args.out or vlm_raw_path(args.dataset)
    records = list(iter_records(path))
    if not records:
        print(f"[summarize] empty or missing: {path}")
        return

    expect = args.expect if args.expect is not None else get_spec(args.dataset).n_attrs
    counts = [len(r["attrs"]) for r in records]

    print("=" * 70)
    print(f"DATA PREVIEW  ({path})")
    print("-" * 70)
    for r in records[:args.preview]:
        print(f"  uq={r['uq_idx']:>5}  class_id={r['class_id']:>3}  "
              f"{r['class_name']:<24}  attrs={len(r['attrs'])}")
        for a in r["attrs"][:4]:
            print(f"      - {a}")
        if len(r["attrs"]) > 4:
            print(f"      … (+{len(r['attrs']) - 4} more)")

    print("=" * 70)
    print(f"VALIDATION  (expect attrs == {expect})")
    print("-" * 70)
    off = [r for r in records if len(r["attrs"]) != expect]
    empty = [r for r in records if len(r["attrs"]) == 0]
    dup_uq = [uq for uq, n in Counter(r["uq_idx"] for r in records).items() if n > 1]

    print(f"  attrs count != {expect} : {len(off)} records")
    for r in off[:args.max_list]:
        print(f"      uq={r['uq_idx']:>5}  {r['class_name']:<24}  attrs={len(r['attrs'])}")
    if len(off) > args.max_list:
        print(f"      … {len(off) - args.max_list} more (increase --max-list to view)")
    print(f"  empty-attr records   : {len(empty)}  "
          f"{[r['uq_idx'] for r in empty][:args.max_list]}")
    print(f"  duplicate uq_idx     : {len(dup_uq)}  {dup_uq[:args.max_list]}")

    by_class = defaultdict(list)
    name_of = {}
    for r in records:
        by_class[r["class_id"]].append(len(r["attrs"]))
        name_of[r["class_id"]] = r["class_name"]
    class_addup = {c: sum(v) for c, v in by_class.items()}
    imgs_per_class = {c: len(v) for c, v in by_class.items()}
    cmin = min(class_addup.items(), key=lambda kv: kv[1])
    cmax = max(class_addup.items(), key=lambda kv: kv[1])

    print("=" * 70)
    print("SUMMARY")
    print("-" * 70)
    print(f"  records (images)         : {len(records)}")
    print(f"  classes                  : {len(by_class)}")
    print(f"  total attrs (sum all img): {sum(counts)}")
    print("  —— attrs count per image ——")
    print(f"    min / max              : {min(counts)} / {max(counts)}")
    print(f"    mean                   : {statistics.mean(counts):.3f}")
    print(f"    variance (population)  : {statistics.pvariance(counts):.3f}")
    print(f"    std (population)       : {statistics.pstdev(counts):.3f}")
    print(f"    histogram {{attrs: records}} : {dict(sorted(Counter(counts).items()))}")
    print("  —— per class ——")
    print(f"    imgs/class avg/min/max : {statistics.mean(imgs_per_class.values()):.2f} / "
          f"{min(imgs_per_class.values())} / {max(imgs_per_class.values())}")
    print(f"    attrs sum/class avg    : {statistics.mean(class_addup.values()):.2f}")
    print(f"    class with fewest attrs: class_id={cmin[0]} {name_of[cmin[0]]!r} → {cmin[1]}")
    print(f"    class with most attrs  : class_id={cmax[0]} {name_of[cmax[0]]!r} → {cmax[1]}")
    print("=" * 70)


def main():
    p = argparse.ArgumentParser(description="VLM attribute generation")
    p.add_argument("--dataset", default="cub", help="dataset name (default: cub)")
    p.add_argument("--out", default=None,
                   help="override output path; default attrs_gen/out/vlm_raw/{dataset}.jsonl")
    p.add_argument("--limit", type=int, default=None,
                   help="only run the first N images (counted after skipping completed); for smoke testing")
    p.add_argument("--workers", type=int, default=4, help="number of concurrent threads")
    p.add_argument("--model", default=None, help="override the VLM model name")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=512)
    p.add_argument("--content-retries", type=int, default=3,
                   help="retry limit for content-validation (empty/non-English) failures")
    p.add_argument("--salvage-non-english", action="store_true",
                   help="when still non-English after retries, strip CJK annotations and keep the English attributes instead of dropping the whole image")
    p.add_argument("--enable_compress", type=int, default=0,
                   help="1=scale large images (>2MB) to 1280px and compress on demand (avoid 413); 0 (default)=skip images that trigger 413")
    p.add_argument("--disable_validation", type=int, default=0,
                   help="1=skip text checks (no retry on empty/non-Latin), accept the first return; 0 (default)=validate + retry")
    p.add_argument("--verbose", action="store_true", help="print each successful item")
    p.add_argument("--summarize", action="store_true",
                   help="no API calls; only preview/validate/summarize existing output")
    p.add_argument("--expect", type=int, default=None,
                   help="[summarize] expected attrs per record; defaults to the dataset spec.n_attrs")
    p.add_argument("--preview", type=int, default=0, help="[summarize] number of records to preview")
    p.add_argument("--max-list", type=int, default=50, help="[summarize] max number of anomalous items to list")
    args = p.parse_args()

    if args.summarize:
        summarize(args)
    else:
        generate(args)


if __name__ == "__main__":
    main()
