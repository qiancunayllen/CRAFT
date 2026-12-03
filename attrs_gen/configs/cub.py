import os
import pickle

from attrs_gen.configs.base import (
    DatasetReader, DatasetSpec, _readable_class, load_dotenv_once,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class CubReader(DatasetReader):
    name = "cub"
    _USE_SSB_SPLITS = True
    _PROP_TRAIN_LABELS = 0.5

    def class_name_from_path(self, image_path):
        folder = os.path.basename(os.path.dirname(os.path.abspath(image_path)))
        return _readable_class(folder)

    def _train_classes(self):
        if not self._USE_SSB_SPLITS:
            return list(range(100))
        pkl = os.path.join(REPO_ROOT, "data", "ssb_splits", "cub_osr_splits.pkl")
        with open(pkl, "rb") as f:
            info = pickle.load(f)
        return list(info["known_classes"])

    def iter_items(self):
        load_dotenv_once()
        from data.cub import get_cub_datasets

        datasets = get_cub_datasets(
            train_transform=None, test_transform=None,
            train_classes=self._train_classes(),
            prop_train_labels=self._PROP_TRAIN_LABELS,
            split_train_val=False,
        )
        labelled = datasets["train_labelled"]

        root = labelled.root
        base = labelled.base_folder
        for row, uq in zip(labelled.data.itertuples(index=False), labelled.uq_idxs):
            rel_filepath = os.path.join(base, row.filepath)
            yield {
                "uq_idx": int(uq),
                "class_id": int(row.target) - 1,
                "class_name": _readable_class(os.path.dirname(row.filepath)),
                "filepath": rel_filepath,
                "image_path": os.path.join(root, base, row.filepath),
            }


VLM_PROMPT = """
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


INTER_PROMPT = '''You are deduplicating atomic visual attributes from a POOL collected across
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


SPEC = DatasetSpec(
    name="cub", parent_class="bird", reader_cls=CubReader, n_attrs=10,
    prompts={
        "vlm": VLM_PROMPT,
        "atomize": ATOMIZE_PROMPT,
        "merge": MERGE_PROMPT,
        "inter": INTER_PROMPT,
    },
)
