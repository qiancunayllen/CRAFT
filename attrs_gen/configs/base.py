import json
import os
import re
from dataclasses import dataclass, field

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def taxonomy_vocab(taxonomy_path):
    if not taxonomy_path or not os.path.exists(taxonomy_path):
        return {"regions": "", "colors": "", "shapes": "", "patterns": ""}
    with open(taxonomy_path, encoding="utf-8") as f:
        tax = json.load(f)
    regions = [k.replace("_", " ") for k in tax.get("part_equivalences", {})]
    colors = list(tax.get("color_families", {}).keys())
    shapes = [row[0] for row in tax.get("shape_synonyms", []) if row]
    patterns = [row[0] for row in tax.get("pattern_synonyms", []) if row]
    return {
        "regions": ", ".join(regions),
        "colors": ", ".join(colors),
        "shapes": ", ".join(shapes),
        "patterns": ", ".join(patterns),
    }

def _readable_class(folder):
    name = re.sub(r"^\d+\.", "", folder).replace("_", " ").strip()
    return name or None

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


class DatasetReader:
    name = None

    def __init__(self):
        if self.name is None:
            raise TypeError("DatasetReader subclasses must set the class attribute name")

    def class_name_from_path(self, image_path):
        raise NotImplementedError

    def iter_items(self):
        raise NotImplementedError(f"{self.name}.iter_items not implemented")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    parent_class: str
    reader_cls: type
    n_attrs: int = 10
    taxonomy: str = None
    prompts: dict = field(default_factory=dict)
    headnoun_guard: dict = None
    brand_blocklist: tuple = ()
