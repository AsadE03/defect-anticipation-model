"""A full run end to end with stand-in models: card check, ranking with a new product's own entries, mix 20, named
forms and lanes, the GPU stages (parts, drawings, detector) and the HTML report."""
import hashlib
import json
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import yaml
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_detect import StubFinder, disc_img                         # noqa: E402
from stubs_inpaint import Inp                                     # noqa: E402

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "scripts"))


def fake_embed(texts):
    v = np.array([np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=16) for t in texts])
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def make_run(tmp: Path):
    import run as DM
    from anticipate import knowledge as K, learn as L
    with DM.KC.original():
        card = K.load_cards(dataset="mvtec_ad")["transistor"]
    v = {f: getattr(card, f) for f in ("product", "material", "surface_finish", "features", "handling", "imaging",
                                       "process_route", "inspection_points", "part_layout", "materials", "imaging_tags",
                                       "layout_kind") if getattr(card, f)}
    run = tmp / "run"; (run / "input" / "good").mkdir(parents=True)
    (run / "input" / "card.yaml").write_text(yaml.safe_dump({"transistor": dict(v, object_name="transistor")}), encoding="utf-8")
    for i in range(8):
        Image.fromarray(disc_img()).save(run / "input" / "good" / f"good_{i:03d}.png")
    d = run / "input" / "defects" / "crack"; d.mkdir(parents=True)
    for i in range(3):
        a = disc_img(); a[60:70, 60:90] = 0; Image.fromarray(a).save(d / f"{i}.png")
    (run / "demo.json").write_text(json.dumps({"as_new": "mvtec_ad/transistor", "train_on": ["visa"]}), encoding="utf-8")
    base = next(e for e in L.load_blind("mvtec_ad")[0] if e.id.startswith("b.trans."))
    new = dict(DM.entry_dict(base), id="d.transistor.lead_bend")
    (run / "02_entries.yaml").write_text(yaml.safe_dump([new]), encoding="utf-8")
    (run / "02_sources.yaml").write_text(yaml.safe_dump({}), encoding="utf-8")
    return run


def test_run_cpu_and_gpu_stages(tmp_path, monkeypatch):
    from anticipate import knowledge as K
    monkeypatch.setattr(K, "load_ontology", K.load_ontology)        # family_eval swaps these on import; put them back after
    monkeypatch.setattr(K, "load_cards", K.load_cards)
    import run as DM
    import run_gpu as G
    import anticipate.evaluate as EV
    import anticipate.regions as RG
    import anticipate.render as RD
    monkeypatch.setattr(EV, "embed", fake_embed)
    run = make_run(tmp_path)
    card, obj = DM.load_card(run)
    assert obj == "transistor" and DM.check_card(card)["ok"]

    kb, _, new = DM.pool(run)                                        # as new: earlier entries for it left out
    assert [e.id for e in new] == ["d.transistor.lead_bend"]
    assert not any(e.id.startswith("b.trans.") for e in kb)
    DM.cmd_rank(NS(run=str(run)))
    rk = json.loads((run / "03_ranked.json").read_text())
    mix = json.loads((run / "04_mix20.json").read_text())
    assert len(rk["product_card_top10"]) == 10 and len(rk["family_only_top10"]) == 10
    assert 10 <= len(mix) <= 20 and mix[:10] == [dict(r, list="product card") for r in rk["product_card_top10"]]

    for tag in ("own", "fam"):                                       # the namer's job, one or two forms per entry
        ids = [e["id"] for e in json.loads((run / "naming" / f"{tag}.json").read_text())["entries"]]
        names = {i: [{"name": f"{tag} form {k} of {i}", "look": "a dark mark"} for k in range(1 + j % 2)] for j, i in enumerate(ids)}
        (run / "naming" / f"names_{tag}.json").write_text(json.dumps(names), encoding="utf-8")
    DM.cmd_plan(NS(run=str(run)))
    forms = json.loads((run / "05_forms.json").read_text())
    assert {f["source"] for f in forms} == {"own", "family"} and all(f["lane"] for f in forms)
    assert json.loads((run / "06_inspection_plan.json").read_text())["counts"]
    monkeypatch.setattr(RG, "PartFinder", StubFinder)
    monkeypatch.setattr(RD, "Inpainter", Inp)
    G.cmd_parts(NS(run=str(run)))
    assert (run / "07_parts" / "overlay.png").exists() and json.loads((run / "07_parts" / "parts.json").read_text())["parts"]
    G.cmd_draw(NS(run=str(run), n=6, steps=2, lora=None, lora_dir="lora"))
    assert (run / "08_drawings" / "named" / "meta.jsonl").exists() and not (run / "08_drawings" / "ours").exists()
    drawn = {f["name"] for f in forms if f["lane"] == "render"}
    assert all(any(n in p for n in drawn) for p in Inp.prompts)

    DM.cmd_report(NS(run=str(run), outputs=None))
    html = (run / "report.html").read_text(encoding="utf-8")
    assert "d.transistor.lead_bend" in html and "<img" in html
