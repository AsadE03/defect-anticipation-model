"""Load and validate the knowledge base and the metadata cards, retrieve candidate defect modes, and freeze both.

The knowledge base maps manufacturing processes to the defect modes they can cause; every entry cites a source.
A metadata card describes one product: material, features, handling and an ordered process route. Cards may not
contain defect words, so that nothing about the answer leaks into the input.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml

DATA = Path(__file__).resolve().parent.parent / "data"
RENDER_CLASSES = {"local_surface", "geometric", "dimensional", "structural", "photometric", "marking", "logical",
                  "not_visual"}
DETECTABILITY = {"visible_as_configured", "other_imaging", "not_visual"}
# Words that name a defect. Cards must not contain them (see card_leaks).
DEFECT_WORDS = {"crack", "cracked", "scratch", "dent", "dented", "chip", "chipped", "burr", "flash", "void", "seam",
                "fold", "lap", "burst", "stain", "mould", "mold", "rust", "corrosion", "missing", "broken", "defect",
                "defective", "damage", "damaged", "contamination", "spot", "hole", "tear", "fray", "split", "bent",
                "misaligned", "misplaced", "flipped", "swapped", "faulty", "scuff", "gouge", "nick", "blister"}


@dataclass
class Entry:
    id: str
    process: list[str]
    mode: str
    synonyms: list[str]
    feature_type: list[str]
    mechanism: str
    visual_descriptors: str
    render_class: str
    detectability: str
    source: dict
    shape: str = "area"                 # how it looks when drawn (data/ontology.yaml shapes)
    dimension: str | None = None        # quantity a geometric or structural mode changes (measure.py)
    check_with: dict | None = None      # {method, measures, source} for modes the camera cannot see
    materials: list[str] | None = None  # material groups it applies to, when narrower than its processes' groups
    examples: list[str] | None = None   # family entries: kinds of products it is reported on (not the test products)

    @property
    def words(self) -> set[str]:
        return set(re.findall(r"[a-z]+", (self.mode + " " + " ".join(self.synonyms)).lower()))


@dataclass
class Card:
    key: str
    product: str
    material: str
    surface_finish: str
    features: list[str]
    handling: str
    imaging: str
    process_route: list[dict]
    inspection_points: list[str] = field(default_factory=list)
    part_layout: dict | None = None     # optional: part -> [start, end] (or a list of such bands), see layout_kind
    materials: list[str] = field(default_factory=list)      # material names from data/ontology.yaml
    imaging_tags: list[str] = field(default_factory=list)   # e.g. top view, backlight (ontology imaging_tags)
    dataset: str = "mvtec_ad"
    layout_kind: str = "axial"          # axial: along the long axis, 0 = wider end; radial: rings, 0 = centre;
                                        # across: left to right across the whole photo (for a strip running through it)
                                        # down: top to bottom of the object's box (fixed-orientation photos)

    @property
    def processes(self) -> list[str]:
        seen = []
        for step in self.process_route:
            if step["process"] not in seen:
                seen.append(step["process"])
        return seen

    def summary(self) -> str:
        route = "; ".join(f"{i + 1}. {s['op']}" for i, s in enumerate(self.process_route))
        return (f"Product: {self.product}. Material: {self.material}. Surface: {self.surface_finish}. "
                f"Parts: {', '.join(self.features)}. Handling: {self.handling}. Process route: {route}.")


def load_sources(data: Path = DATA) -> dict:
    return yaml.safe_load((data / "kb" / "sources.yaml").read_text(encoding="utf-8"))


def load_kb(data: Path = DATA) -> list[Entry]:
    entries = []
    for f in sorted((data / "kb").glob("*.yaml")):
        if f.name == "sources.yaml":
            continue
        for raw in yaml.safe_load(f.read_text(encoding="utf-8")) or []:
            entries.append(Entry(**raw))
    return entries


def load_cards(data: Path = DATA, dataset: str | None = None) -> dict[str, Card]:
    """Cards from data/cards/*.yaml; cards.yaml holds MVTec AD, other files are named after their dataset."""
    out = {}
    for f in sorted((data / "cards").glob("*.yaml")):
        ds = "mvtec_ad" if f.stem == "cards" else f.stem
        if dataset and ds != dataset:
            continue
        for k, v in (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).items():
            out[k] = Card(key=k, dataset=ds, **v)
    return out


@dataclass
class Ontology:
    """The shared vocabulary of data/ontology.yaml: process families, material groups and part types."""
    family: dict            # process name -> family
    family_materials: dict  # family -> set of material groups
    process_materials: dict  # process name -> set of material groups, where it overrides its family
    group: dict             # material name -> group
    part_type: dict         # part name -> part type
    shapes: set
    dimensions: set
    imaging_tags: set

    def families(self, processes) -> set[str]:
        return {self.family[p] for p in processes if p in self.family}

    def process_groups(self, p: str) -> set[str]:
        return self.process_materials.get(p) or self.family_materials.get(self.family.get(p), set())

    def entry_groups(self, e: "Entry") -> set[str]:
        if e.materials:
            return set(e.materials)
        return set().union(*[self.process_groups(p) for p in e.process] or [set()])

    def families_strict(self, processes) -> set[str]:
        """Families without the generic handling family, which says little about what a product is."""
        return self.families(processes) - {"handling"}

    def card_groups(self, c: "Card") -> set[str]:
        return {self.group[m] for m in c.materials if m in self.group}

    def part_types(self, names) -> set[str]:
        return {self.part_type[n] for n in names if n in self.part_type}


def load_ontology(data: Path = DATA) -> Ontology:
    raw = yaml.safe_load((data / "ontology.yaml").read_text(encoding="utf-8"))
    fam, pmat = {}, {}
    for f, v in raw["process_family"].items():
        for p in v["processes"]:
            if isinstance(p, dict):
                (name, groups), = p.items(); fam[name] = f; pmat[name] = set(groups)
            else:
                fam[p] = f
    fmat = {f: set(v["materials"]) for f, v in raw["process_family"].items()}
    grp = {m: g for g, ms in raw["material_group"].items() for m in ms}
    pt = {n: t for t, ns in raw["part_type"].items() for n in ns}
    pt.update({t: t for t in raw["part_type"] if t not in pt})     # the type names themselves, for generic entries
    return Ontology(fam, fmat, pmat, grp, pt, set(raw["shapes"]), set(raw["dimensions"]), set(raw["imaging_tags"]))


def validate(kb: list[Entry], cards: dict[str, Card], sources: dict, ont: Ontology | None = None) -> list[str]:
    """Return a list of problems; an empty list means the artefacts are consistent."""
    problems, ids = [], set()
    if ont is not None:
        problems += validate_ontology(kb, cards, sources, ont)
    for e in kb:
        if e.id in ids:
            problems.append(f"duplicate id {e.id}")
        ids.add(e.id)
        if e.render_class not in RENDER_CLASSES:
            problems.append(f"{e.id}: unknown render_class {e.render_class}")
        if e.detectability not in DETECTABILITY:
            problems.append(f"{e.id}: unknown detectability {e.detectability}")
        if e.source.get("key") not in sources:
            problems.append(f"{e.id}: source key {e.source.get('key')} not in sources.yaml")
        if not e.source.get("locator"):
            problems.append(f"{e.id}: source has no locator")
    for c in cards.values():
        problems += [f"card {c.key}: contains defect word '{w}'" for w in card_leaks(c)]
        for step in c.process_route:
            if not {"op", "process"} <= set(step):
                problems.append(f"card {c.key}: process step missing op or process")
    return problems


def validate_ontology(kb: list[Entry], cards: dict[str, Card], sources: dict, ont: Ontology) -> list[str]:
    """Every process, part, material and tag must be in the ontology; modes the camera cannot see need a check."""
    p = []
    for e in kb:
        p += [f"{e.id}: process '{x}' not in ontology" for x in e.process if x not in ont.family]
        p += [f"{e.id}: part '{x}' not in ontology" for x in e.feature_type if x not in ont.part_type]
        if e.shape not in ont.shapes:
            p.append(f"{e.id}: unknown shape {e.shape}")
        if e.dimension is not None and e.dimension not in ont.dimensions:
            p.append(f"{e.id}: unknown dimension {e.dimension}")
        if e.shape in ("geometric", "structural") and e.dimension is None:
            p.append(f"{e.id}: {e.shape} mode needs a dimension")
        if e.detectability != "visible_as_configured":
            cw = e.check_with or {}
            if not {"method", "measures", "source"} <= set(cw):
                p.append(f"{e.id}: not camera-visible, needs check_with {{method, measures, source}}")
            elif cw["source"].get("key") not in sources:
                p.append(f"{e.id}: check_with source {cw['source'].get('key')} not in sources.yaml")
    for c in cards.values():
        p += [f"card {c.key}: process '{s['process']}' not in ontology" for s in c.process_route
              if s.get("process") not in ont.family]
        p += [f"card {c.key}: part '{x}' not in ontology" for x in c.features if x not in ont.part_type]
        p += [f"card {c.key}: material '{x}' not in ontology" for x in c.materials if x not in ont.group]
        p += [f"card {c.key}: imaging tag '{x}' not in ontology" for x in c.imaging_tags if x not in ont.imaging_tags]
        if not c.materials:
            p.append(f"card {c.key}: no materials")
    return p


ALLOWED_TERMS = ["through-hole"]          # technical names that contain a defect word but describe no defect


def card_leaks(card: Card) -> list[str]:
    text = json.dumps(card.__dict__).lower()
    for t in ALLOWED_TERMS:
        text = text.replace(t, " ")
    return sorted(w for w in DEFECT_WORDS if re.search(rf"\b{w}\b", text))


def retrieve(card: Card, kb: list[Entry]) -> list[Entry]:
    """Every knowledge-base entry whose process appears in the card's process route."""
    procs = set(card.processes)
    return [e for e in kb if procs & set(e.process)]


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 0.0


def retrieval_features(card: Card, e: Entry, ont: Ontology, text_sim: float | None = None) -> dict:
    """How well an entry fits a card, through the ontology rather than exact names (inputs to learn.py)."""
    cf, ef = ont.families(card.processes), ont.families(e.process)
    cg, eg = ont.card_groups(card), ont.entry_groups(e)
    strict = ont.families_strict(card.processes) & ont.families_strict(e.process)
    ct, et = ont.part_types(card.features), ont.part_types(e.feature_type)
    return {"exact": float(bool(set(card.processes) & set(e.process))),
            "family": _jaccard(cf, ef), "family_any": float(bool(strict) or bool(cf & ef and cg & eg)),
            "material": float(bool(cg & eg)), "part_type": float(bool(ct & et)),
            "part_name": float(bool(pair_by_name(e, card))),
            "text": float(text_sim) if text_sim is not None else 0.0,
            "visible": float(e.detectability == "visible_as_configured")}


def soft_score(f: dict) -> float:
    """Fixed score used before a learned model exists: exact process first, then family, material, part, text."""
    return 2 * f["exact"] + f["family"] + 0.5 * f["family_any"] + f["material"] + f["part_type"] + f["text"]


def retrieve_soft(card: Card, kb: list[Entry], ont: Ontology, sims: dict | None = None,
                  top: int = 60) -> list[tuple[Entry, dict]]:
    """Candidates from the whole knowledge base, ranked by ontology fit (and text similarity if given).

    An entry needs at least a shared process family or a shared material group with a shared part type, so a new
    product inherits modes from products made in a similar way or from a similar material."""
    out = []
    for e in kb:
        f = retrieval_features(card, e, ont, (sims or {}).get(e.id))
        if f["exact"] or f["family_any"] or (f["material"] and f["part_type"]):
            out.append((e, f))
    out.sort(key=lambda x: -soft_score(x[1]))
    return out[:top]


def _tokens(s: str) -> set[str]:
    return set(re.findall(r"[a-z]+", s.lower()))


def pair_by_name(entry: Entry, card: Card) -> list[str]:
    return [f for f in card.features if any(_tokens(f) & _tokens(t) for t in entry.feature_type)]


def pair(entry: Entry, card: Card, ont: Ontology | None = None) -> list[str]:
    """Card features an entry's feature_type refers to: by shared words, else by part type, else the whole part."""
    out = pair_by_name(entry, card)
    if not out and ont is not None:
        want = ont.part_types(entry.feature_type) - {"whole"}
        out = [f for f in card.features if ont.part_type.get(f) in want]
    return out or ["whole part"]


def _frozen_files(data: Path) -> list[Path]:
    return sorted(list((data / "kb").glob("*.yaml")) + list((data / "cards").glob("*.yaml"))
                  + list((data / "marks").glob("*.yaml")) + [data / "ontology.yaml"])


def load_marks(key: str, data: Path = DATA) -> dict | None:
    """Part marks for a product (data/marks/*.yaml), or None."""
    for f in sorted((data / "marks").glob("*.yaml")):
        m = (yaml.safe_load(f.read_text(encoding="utf-8")) or {}).get(key)
        if m:
            return m
    return None


def freeze(data: Path = DATA) -> dict:
    """Hash every knowledge-base, card and part-mark file; write data/FREEZE.json and return it."""
    files = _frozen_files(data)
    h = hashlib.sha256()
    per = {}
    for f in files:
        b = f.read_bytes(); per[str(f.relative_to(data))] = hashlib.sha256(b).hexdigest(); h.update(b)
    out = {"sha256": h.hexdigest(), "files": per}
    (data / "FREEZE.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


def check_frozen(data: Path = DATA) -> bool:
    f = data / "FREEZE.json"
    if not f.exists():
        return False
    want = json.loads(f.read_text(encoding="utf-8"))["sha256"]
    files = _frozen_files(data)
    h = hashlib.sha256()
    for p in files:
        h.update(p.read_bytes())
    return h.hexdigest() == want
