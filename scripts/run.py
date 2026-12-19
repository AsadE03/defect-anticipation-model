"""Run the method on a new product: a product process card and photos of good units in, every stage's output out.

Input folder:
    card.yaml        one card, in the data/cards format ({<key>: {product, material, ...}}); may add object_name
    good/            5 to 20 photos of good units
    marks.yaml       optional: the product's parts marked on one good photo (data/marks format, ref = a file in good/)
    defects/         optional: real defect photos (sub-folders name the defect type; <stem>_mask.png beside a photo
                     is its mask) and test_good/ optional good test photos; only used to test the detector

Stages (CPU; the two writing steps follow the prompts in data/, by hand or with a language model):
    python scripts/run.py start  --input <dir> --out <run> [--as-new <dataset>/<product> --bench <bench>]
        01 card check (no defect words, known processes and parts), and the writer packet (run/writer/)
    -> write run/02_entries.yaml and run/02_sources.yaml (data/demo/writer_prompt.md)
    python scripts/run.py rank   --run <run>
        03 product card ranking and family ranking, 04 mix 20, and the naming packets (run/naming/)
    -> write run/naming/names_own.json and names_fam.json (data/naming_prompt.md)
    python scripts/run.py plan   --run <run>
        05 named forms, 06 inspection plan (camera lanes)
    (GPU) python scripts/run_gpu.py parts|draw|detect --run <run>     07 parts, 08 drawings, 09 detector
    python scripts/run.py report --run <run>   ->  run/report.html

--as-new: run a benchmark product as if it were new (to check a run against its real labels). Its card, good
photos and real defects are copied in; the ranker is trained on the other dataset only, and the entries written
earlier for this product are left out of the pool.
"""
import argparse
import base64
import io
import json
import re
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import family_eval as FE                                                    # noqa: E402  (family vocabulary)
import kb_checks as KC                                                      # noqa: E402  (original(), dedup())
from anticipate import compose as C, knowledge as K, learn as L, route as R  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
DATASETS = ("mvtec_ad", "visa")
OTHER = {"mvtec_ad": "visa", "visa": "mvtec_ad"}
# blind entry id prefixes written for each product (data_blind), left out when a product is run as new
BLIND_PREFIX = {"bottle": "glass", "cable": "cable", "capsule": "capsule", "hazelnut": "hazel", "metal_nut": "mnut",
                "pill": "pill", "screw": "screw", "toothbrush": "brush", "transistor": "trans", "zipper": "zip",
                "candle": "candle", "capsules": "softgel", "cashew": "cashew", "chewinggum": "gum",
                "fryum": "snack", "pipe_fryum": "extrudate", "macaroni1": "pasta", "macaroni2": "pasta",
                "pcb1": "pcb", "pcb2": "pcb", "pcb3": "pcb", "pcb4": "pcb"}
IMG = {".png", ".jpg", ".jpeg", ".bmp", ".JPG", ".PNG"}


# ---------------------------------------------------------------- shared
def load_card(run: Path):
    raw = yaml.safe_load((run / "input" / "card.yaml").read_text(encoding="utf-8"))
    (key, v), = raw.items()
    v = dict(v); obj = v.pop("object_name", None)
    return K.Card(key=key, dataset="new", **v), obj or key.replace("_", " ")


def photos(d: Path) -> list[Path]:
    return sorted(p for p in Path(d).glob("*") if p.suffix in IMG and not p.stem.endswith("_mask"))


def cfg(run: Path) -> dict:
    f = run / "demo.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def new_entries(run: Path):
    f = run / "02_entries.yaml"
    raw = yaml.safe_load(f.read_text(encoding="utf-8")) if f.exists() else []
    src = yaml.safe_load((run / "02_sources.yaml").read_text(encoding="utf-8")) if (run / "02_sources.yaml").exists() else {}
    return [K.Entry(**r) for r in raw or []], src or {}


def entry_dict(e) -> dict:
    return {k: v for k, v in e.__dict__.items() if v is not None}


def train_on(datasets, kb, src, embed=None) -> dict:
    """The learned ranker (learn.train) fitted on every product of the given datasets."""
    ont = K.load_ontology(); Xs, ys = [], []
    for ds in datasets:
        gl = L.load_glosses(ds)
        for key, card in K.load_cards(dataset=ds).items():
            ents, X = L.featurise(card, kb, ont, src, embed)
            labs = {k: v for k, v in gl.get(key, {}).items() if v.get("gloss")}
            Xs.append(X); ys.append(L.label(card, ents, labs, ont))
    X, y = np.vstack(Xs), np.concatenate(ys)
    return {"trained_on": list(datasets), "features": L.NAMES, "weights": L.fit(X, y).round(4).tolist(),
            "n": int(len(y)), "positives": int(y.sum())}


# ---------------------------------------------------------------- 01 start
def check_card(card) -> dict:
    with KC.original():
        ont = K.load_ontology()
    known = set(ont.family) | set(FE.ALIAS)
    out = {"key": card.key, "summary": card.summary(), "processes": card.processes,
           "defect_words": K.card_leaks(card),
           "unknown_processes": [p for p in card.processes if p not in known],
           "unknown_parts": [f for f in card.features if f not in ont.part_type],
           "unknown_imaging_tags": [t for t in card.imaging_tags if t not in ont.imaging_tags],
           "families": sorted(FE.ONT.families(FE.map_card(card).processes))}
    out["ok"] = not out["defect_words"]
    return out


def cmd_start(a):
    run = Path(a.out); inp = run / "input"
    if inp.exists():
        shutil.rmtree(inp)
    if a.as_new:
        ds, key = a.as_new.split("/")
        from anticipate import datasets as D
        root = Path(a.bench) / ds
        (inp / "good").mkdir(parents=True)
        with KC.original():
            card = K.load_cards(dataset=ds)[key]
        v = {f: getattr(card, f) for f in ("product", "material", "surface_finish", "features", "handling", "imaging",
                                           "process_route", "inspection_points", "part_layout", "materials",
                                           "imaging_tags", "layout_kind") if getattr(card, f)}
        from anticipate.pipeline import OBJECT_NAME
        v["object_name"] = OBJECT_NAME.get(key, key.replace("_", " "))
        (inp / "card.yaml").write_text(yaml.safe_dump({key: v}, sort_keys=False, allow_unicode=True), encoding="utf-8")
        renamed = {}
        for i, p in enumerate(D.train_good(ds, root, key)[:a.n_good]):
            shutil.copy(p, inp / "good" / f"good_{i:03d}{p.suffix}"); renamed[p.name] = f"good_{i:03d}{p.suffix}"
        marks = K.load_marks(key)
        if marks:                       # point each marked view at its photo's new name (copied in if not among them)
            def ref(v):
                r = v.get("ref", "good_0.png")
                if r not in renamed and (Path(a.marks_dir or "") / key / r).is_file():
                    shutil.copy(Path(a.marks_dir) / key / r, inp / "good" / f"marked_{r}"); renamed[r] = f"marked_{r}"
                return dict(v, ref=renamed[r]) if r in renamed else None
            views = [ref(v) for v in marks["views"]] if marks.get("views") else None
            marks = (dict(marks, views=[v for v in views if v]) if views and any(views) else None) if views is not None else ref(marks)
            if marks:
                (inp / "marks.yaml").write_text(yaml.safe_dump(marks, sort_keys=False), encoding="utf-8")
        items = D.test_items(ds, root, key)
        for it in D.by_label([x for x in items if x["label"] != "good"], limit=a.n_defect).values():
            for x in it:
                d = inp / "defects" / x["label"]; d.mkdir(parents=True, exist_ok=True)
                shutil.copy(x["image"], d / Path(x["image"]).name)
                if x["mask"] and Path(x["mask"]).exists():
                    shutil.copy(x["mask"], d / f"{Path(x['image']).stem}_mask.png")
        (inp / "test_good").mkdir()
        for p in [x["image"] for x in items if x["label"] == "good"][:a.n_defect * 2]:
            shutil.copy(p, inp / "test_good" / Path(p).name)
        conf = {"as_new": a.as_new, "train_on": [OTHER[ds]]}
    else:
        shutil.copytree(a.input, inp)
        conf = {"as_new": None, "train_on": list(DATASETS)}
    (run / "demo.json").write_text(json.dumps(conf, indent=1), encoding="utf-8")
    card, _ = load_card(run)
    chk = check_card(card)
    (run / "01_card.json").write_text(json.dumps(chk, indent=1), encoding="utf-8")
    w = run / "writer"; w.mkdir(exist_ok=True)
    shutil.copy(inp / "card.yaml", w / "card.yaml")
    shutil.copy(K.DATA / "ontology.yaml", w / "ontology.yaml")
    shutil.copy(K.DATA / "demo" / "schema.md", w / "schema.md")
    print(json.dumps(chk, indent=1))
    print(f"good photos: {len(photos(inp / 'good'))}; defects: {len(list((inp / 'defects').rglob('*.*'))) if (inp / 'defects').exists() else 0}")
    print(f"next: from the packet in {w}, write {run / '02_entries.yaml'} and {run / '02_sources.yaml'} (data/demo/writer_prompt.md)")


# ---------------------------------------------------------------- 03 rank, 04 mix 20
def pool(run: Path):
    """Product card entries searched for this product: the new entries, the blind entries of both datasets and the
    author entries; as-new runs leave out the product's earlier entries and the author entries of its dataset."""
    new, nsrc = new_entries(run)
    c = cfg(run)
    kb, src = list(new), {**K.load_sources(), **nsrc}
    for ds in DATASETS:
        b, bs = L.load_blind(ds); kb += b; src.update(bs)
    kb += K.load_kb()
    if c.get("as_new"):
        ds, key = c["as_new"].split("/")
        pre = f"b.{BLIND_PREFIX.get(key, key)}."
        kb = [e for e in kb if not e.id.startswith(pre) and not (e.id[:2] != "b." and e.id[:2] != "d." and L._written_for(e, ds))]
    return kb, src, new


def rank_lists(run: Path, embed=None):
    card, _ = load_card(run)
    c = cfg(run)
    kb, src, new = pool(run)
    errs = []
    with KC.original():
        ont = K.load_ontology()
        for e in new:
            if not any(p in card.processes for p in e.process):
                errs.append(f"{e.id}: process {e.process} not on the card")
            if e.shape not in ont.shapes:
                errs.append(f"{e.id}: shape {e.shape} not in the ontology")
        model = train_on(c.get("train_on", DATASETS), kb, src, embed)
        ranked = L.rank_card(card, model, embed=embed, kb=kb, sources=src)
        own = KC.dedup([(e, K.pair(e, card, ont)[0]) for e, _ in ranked], 10)
    fam_kb, fam_src = L.load_family()
    fcard = FE.map_card(card)
    fmodel = train_on(c.get("train_on", DATASETS), fam_kb, fam_src, embed)
    fam = KC.dedup([(e, K.pair(e, fcard, FE.ONT)[0]) for e, _ in L.rank_card(fcard, fmodel, embed=embed, kb=fam_kb, sources=fam_src)], 10)
    mix = C.mix([(e, p) for e, p in own], [(e, p) for e, p in fam], embed=embed)
    return card, own, fam, mix, errs, len(kb)


def cmd_rank(a):
    run = Path(a.run)
    card, own, fam, mix, errs, n = rank_lists(run)
    row = lambda e, p: {"id": e.id, "mode": e.mode, "process": e.process, "part": p, "source": e.source.get("key")}
    (run / "03_ranked.json").write_text(json.dumps({"pool": n, "entry_problems": errs,
                                                    "product_card_top10": [row(e, p) for e, p in own],
                                                    "family_only_top10": [row(e, p) for e, p in fam]}, indent=1), encoding="utf-8")
    fam_ids = {e.id for e, _ in fam}
    (run / "04_mix20.json").write_text(json.dumps([dict(row(e, p), list="family" if e.id in fam_ids else "product card")
                                                   for e, p in mix], indent=1), encoding="utf-8")
    nd = run / "naming"; nd.mkdir(exist_ok=True)
    photo = photos(run / "input" / "good")[0]
    shutil.copy(photo, nd / f"photo{photo.suffix}")
    kept_fam = [e for e, _ in mix if e.id in fam_ids]
    for tag, ents in (("own", [e for e, _ in own]), ("fam", kept_fam)):
        pk = {"product": card.key, "photo": f"photo{photo.suffix}",
              "card": {"product": card.product, "material": card.material, "surface_finish": card.surface_finish,
                       "parts": card.features, "imaging": card.imaging, "handling": card.handling,
                       "process_steps": [s.get("op") for s in card.process_route]},
              "entries": [{"id": e.id, "defect": e.mode, "also_called": e.synonyms, "where": e.feature_type,
                           "cause": e.mechanism, "looks_like": e.visual_descriptors} for e in ents]}
        (nd / f"{tag}.json").write_text(json.dumps(pk, indent=1), encoding="utf-8")
    print(f"pool {n} entries; product card top 10: {[e.mode for e, _ in own]}")
    print(f"family only top 10: {[e.mode for e, _ in fam]}; mix 20 keeps {len(mix)}")
    if errs:
        print("!! entry problems:", errs)
    print(f"next: name the forms following data/naming_prompt.md with {nd}/own.json and fam.json, writing names_own.json and names_fam.json")


# ---------------------------------------------------------------- 05 forms, 06 lanes
def forms(run: Path):
    card, _ = load_card(run)
    kb, _, _ = pool(run)
    by = {e.id: e for e in kb + L.load_family()[0]}
    nd = run / "naming"; out = {}
    for tag, src in (("own", "own"), ("fam", "family")):
        ids = [e["id"] for e in json.loads((nd / f"{tag}.json").read_text(encoding="utf-8"))["entries"]]
        names = json.loads((nd / f"names_{tag}.json").read_text(encoding="utf-8"))
        missing = [i for i in ids if not names.get(i)]
        assert not missing, f"unnamed {tag} entries: {missing}"
        out[src] = [{"entry": i, "source": src, **f[r], "lane": R.lane(by[i], card), "entry_data": entry_dict(by[i])}
                    for r in range(3) for i, f in ((i, names[i]) for i in ids) if len(f) > r]
    own, fam = out["own"], out["family"]
    mixed = [x for pair in zip(own, fam) for x in pair] + own[len(fam):] + fam[len(own):]
    plan = R.plan(card, [by[i] for i in dict.fromkeys(f["entry"] for f in mixed)])
    return mixed, plan


def cmd_plan(a):
    run = Path(a.run)
    mixed, plan = forms(run)
    (run / "05_forms.json").write_text(json.dumps(mixed, indent=1), encoding="utf-8")
    (run / "06_inspection_plan.json").write_text(json.dumps(plan, indent=1), encoding="utf-8")
    print(f"forms {len(mixed)} ({sum(f['lane'] == 'render' for f in mixed)} to draw); lanes {plan['counts']}")
    print(f"next (GPU): python scripts/run_gpu.py parts --run {run}; then draw, and detect if defect photos were given")


# ---------------------------------------------------------------- report
CSS = """body{font:15px/1.5 Georgia,'Times New Roman',serif;color:#1d1d1f;background:#fff;max-width:1080px;margin:28px auto;padding:0 20px}
h1{font:600 26px Helvetica,Arial,sans-serif;margin:0 0 4px}h2{font:600 18px Helvetica,Arial,sans-serif;border-bottom:2px solid #1e3d47;
padding-bottom:4px;margin-top:34px}.sub{color:#555}table{border-collapse:collapse;width:100%;font:13px Helvetica,Arial,sans-serif;margin:8px 0}
th{background:#1e3d47;color:#fff;text-align:left;padding:5px 7px}td{border-bottom:1px solid #ddd;padding:5px 7px;vertical-align:top}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(230px,1fr));gap:12px}.card{border:1px solid #ccc;padding:6px;font:12px Helvetica,Arial,sans-serif}
.card img{width:49%}.thumbs img{height:130px;margin:2px}.warn{color:#9a3412}.tag{font:11px Helvetica,Arial,sans-serif;padding:1px 6px;border:1px solid #1e3d47;border-radius:3px}"""


def _b64(img, fmt="JPEG") -> str:
    buf = io.BytesIO(); img.save(buf, fmt, quality=88)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buf.getvalue()).decode()


def _thumb(p: Path, h: int = 260):
    from PIL import Image
    im = Image.open(p).convert("RGB"); im.thumbnail((h * 3, h)); return _b64(im)


def _crop_pair(before_p: Path, after_p: Path, mask_p: Path):
    from PIL import Image
    a = Image.open(after_p).convert("RGB"); b = Image.open(before_p).convert("RGB").resize(a.size)
    m = np.asarray(Image.open(mask_p).convert("L").resize(a.size)) > 0
    ys, xs = np.nonzero(m)
    if not len(xs):
        return _b64(b.resize((256, 256))), _b64(a.resize((256, 256)))
    cx, cy = (xs.min() + xs.max()) // 2, (ys.min() + ys.max()) // 2
    s = int(max(96, 2.2 * max(xs.max() - xs.min(), ys.max() - ys.min())))
    box = (max(0, cx - s // 2), max(0, cy - s // 2), min(a.size[0], cx + s // 2), min(a.size[1], cy + s // 2))
    return _b64(b.crop(box).resize((256, 256))), _b64(a.crop(box).resize((256, 256)))


def esc(s) -> str:
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def cmd_report(a):
    run = Path(a.run)
    if a.outputs:
        with zipfile.ZipFile(a.outputs) as z:
            for n in z.namelist():
                if n.startswith("demo/"):
                    t = run / n[len("demo/"):]; t.parent.mkdir(parents=True, exist_ok=True); t.write_bytes(z.read(n))
    card, _ = load_card(run)
    J = lambda f: json.loads((run / f).read_text(encoding="utf-8")) if (run / f).exists() else None
    chk, rk, mix, fm, plan = J("01_card.json"), J("03_ranked.json"), J("04_mix20.json"), J("05_forms.json"), J("06_inspection_plan.json")
    new, nsrc = new_entries(run)
    H = [f"<!doctype html><html><head><meta charset='utf-8'><title>Defect anticipation: {esc(card.key)}</title><style>{CSS}</style></head><body>",
         f"<h1>Defect anticipation: {esc(card.product)}</h1><p class='sub'>Every stage of one run, from the product process card "
         f"and photos of good units. {('Run as a new product: ' + esc(cfg(run)['as_new'])) if cfg(run).get('as_new') else ''}</p>"]
    H.append("<h2>Inputs</h2><table>" + "".join(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td></tr>" for k, v in (
        ("Product", card.product), ("Material", card.material), ("Surface finish", card.surface_finish),
        ("Parts", ", ".join(card.features)), ("Handling", card.handling), ("Imaging", card.imaging),
        ("Process route", "; ".join(f"{i + 1}. {s['op']} ({s['process']})" for i, s in enumerate(card.process_route))))) + "</table>")
    H.append("<div class='thumbs'>" + "".join(f"<img src='{_thumb(p, 130)}'>" for p in photos(run / "input" / "good")[:6]) + "</div>")
    if chk:
        H.append("<h2>1. Card check</h2><p>Defect words on the card: " + (esc(", ".join(chk["defect_words"])) or "none") +
                 ". Process families reached: " + esc(", ".join(chk["families"])) + ".</p>")
        for k in ("unknown_processes", "unknown_parts"):
            if chk[k]:
                H.append(f"<p class='warn'>Not in the vocabulary ({k.split('_')[1]}): {esc(', '.join(chk[k]))}</p>")
    if new:
        H.append(f"<h2>2. Product card entries written for this product ({len(new)})</h2><table><tr><th>Defect</th><th>Process</th><th>Part</th><th>Looks like</th><th>Source</th></tr>")
        for e in new:
            s = nsrc.get(e.source.get("key"), {})
            H.append(f"<tr><td>{esc(e.mode)}</td><td>{esc(', '.join(e.process))}</td><td>{esc(', '.join(e.feature_type))}</td>"
                     f"<td>{esc(e.visual_descriptors)}</td><td>{esc(s.get('cite', e.source.get('key')))}<br><i>{esc(e.source.get('locator', ''))}</i></td></tr>")
        H.append("</table>")
    if rk:
        H.append(f"<h2>3. Ranking</h2><p>Pool of {rk['pool']} product card entries; the ranker orders them for this card.</p><table><tr><th>#</th><th>Product card top 10</th><th>Family only top 10</th></tr>")
        for i in range(10):
            o = rk["product_card_top10"][i] if i < len(rk["product_card_top10"]) else None
            f = rk["family_only_top10"][i] if i < len(rk["family_only_top10"]) else None
            H.append(f"<tr><td>{i + 1}</td><td>{esc(o['mode']) + ' <i>(' + esc(o['part']) + ')</i>' if o else ''}</td>"
                     f"<td>{esc(f['mode']) + ' <i>(' + esc(', '.join(f['process'])) + ')</i>' if f else ''}</td></tr>")
        H.append("</table>")
    if mix:
        H.append(f"<h2>4. Final list: mix 20 ({len(mix)} entries)</h2><table><tr><th>List</th><th>Defect</th><th>Process</th><th>Part</th></tr>" +
                 "".join(f"<tr><td><span class='tag'>{esc(m['list'])}</span></td><td>{esc(m['mode'])}</td><td>{esc(', '.join(m['process']))}</td><td>{esc(m['part'])}</td></tr>" for m in mix) + "</table>")
    if fm:
        H.append(f"<h2>5. Named forms ({len(fm)})</h2><table><tr><th>Form</th><th>Looks like</th><th>From</th><th>Lane</th></tr>" +
                 "".join(f"<tr><td>{esc(f['name'])}</td><td>{esc(f['look'])}</td><td>{esc(f['entry_data']['mode'])} <span class='tag'>{esc(f['source'])}</span></td><td>{esc(f['lane'])}</td></tr>" for f in fm) + "</table>")
    if plan:
        H.append("<h2>6. Inspection plan by camera lane</h2><p>" + ", ".join(f"{esc(k)}: {v}" for k, v in plan["counts"].items()) + "</p><table><tr><th>Lane</th><th>Defect</th><th>How it is checked</th></tr>")
        for ln, rows in plan["lanes"].items():
            for r in rows:
                how = {"render": "drawn and learned by the detector", "measure": f"measured ({r.get('dimension') or 'shape'})"}.get(ln, f"{r.get('method', '')}")
                H.append(f"<tr><td>{esc(ln)}</td><td>{esc(r['mode'])}</td><td>{esc(how)}</td></tr>")
        H.append("</table>")
    pd = run / "07_parts"
    if (pd / "overlay.png").exists():
        info = json.loads((pd / "parts.json").read_text(encoding="utf-8")) if (pd / "parts.json").exists() else {}
        H.append(f"<h2>7. Parts found on a good photo</h2><p>{esc(info.get('how', ''))}</p><img style='max-width:520px' src='{_thumb(pd / 'overlay.png', 420)}'>")
    dd = run / "08_drawings" / "named"
    if dd.is_dir():
        meta = [json.loads(l) for l in (dd / "meta.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        H.append(f"<h2>8. Drawings ({len(meta)}): region before and after</h2><div class='grid'>")
        by_prompt = {}
        for f in fm or []:
            by_prompt.setdefault(f["name"], f)
        for m in meta:
            b, af = _crop_pair(run / "input" / "good" / m["base"], dd / f"{m['i']:03d}.jpg", dd / f"{m['i']:03d}_mask.png")
            name = next((n for n in by_prompt if f", {n}, on " in m["prompt"]), m.get("entry", ""))
            H.append(f"<div class='card'><img src='{b}'><img src='{af}'><br><b>{esc(name)}</b> on {esc(m.get('part', ''))}</div>")
        H.append("</div>")
    det = J("09_detector.json")
    if det:
        H.append("<h2>9. Detector on the real defects</h2><table><tr><th>Trained on</th><th>Image AUROC</th><th>Pixel AUROC</th></tr>" +
                 "".join(f"<tr><td>{esc(k)}</td><td>{v.get('image_auroc', float('nan')):.3f}</td><td>{v.get('pixel_auroc', float('nan')):.3f}</td></tr>"
                         for k, v in det.get("results", {}).items() if isinstance(v, dict) and "image_auroc" in v) + "</table>"
                 f"<p class='sub'>{det.get('n_good_test', 0)} good and {det.get('n_defect_test', 0)} defect test photos.</p>")
    H.append("</body></html>")
    (run / "report.html").write_text("\n".join(H), encoding="utf-8")
    print("wrote", run / "report.html")


def main():
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("start"); s.add_argument("--input"); s.add_argument("--out", required=True)
    s.add_argument("--as-new"); s.add_argument("--bench"); s.add_argument("--n-good", type=int, default=20)
    s.add_argument("--n-defect", type=int, default=10)
    s.add_argument("--marks-dir", help="as-new: the marked photos (images/mvtec_ad), so marks whose photo is not copied keep it")
    r = sub.add_parser("rank"); r.add_argument("--run", required=True)
    sub.add_parser("plan").add_argument("--run", required=True)
    p = sub.add_parser("report"); p.add_argument("--run", required=True)
    p.add_argument("--outputs", help="optional zip of GPU-stage outputs made on another machine (paths under demo/)")
    a = ap.parse_args()
    if a.cmd == "start" and not (a.input or (a.as_new and a.bench)):
        ap.error("start needs --input, or --as-new with --bench")
    {"start": cmd_start, "rank": cmd_rank, "plan": cmd_plan, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
