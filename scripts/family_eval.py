"""Does a knowledge base written per process family, for no product, predict the defects of new products? (CPU)

Everything is read in the family vocabulary (data_family/vocabulary.yaml): card process names are mapped through its
aliases, the ontology's process families are replaced by the vocabulary's. Knowledge bases compared, top 10,
automatic matching against the label glosses, the learned model trained on the other dataset:
  family            data_family alone (written for no product)
  blind             the per-product blind entries + the other dataset's author entries (as in blind_comparison.py)
  family+blind      both
Methods: exact, soft, learned, exact+learned. Plus a family ablation on 'family' (exact+learned): for each product,
coverage with the entries of one family on its route removed, to show the knowledge arrives through the process.

    python scripts/family_eval.py        writes docs/family_eval.json and prints the tables
"""
import dataclasses
import functools
import json
from collections import defaultdict

import numpy as np
import yaml

from anticipate import knowledge as K, learn as L
from anticipate.evaluate import score
from anticipate.rank import build, rank, top_k_modes

VOC = yaml.safe_load((K.DATA.parent / "data_family" / "vocabulary.yaml").read_text(encoding="utf-8"))
ALIAS = VOC["aliases"]
_load_ont, _load_cards = K.load_ontology, K.load_cards


def family_ontology():
    o = _load_ont()
    fam = {p: f for f, v in VOC["families"].items() for p in v["processes"]}
    fmat = {f: set(v["materials"]) for f, v in VOC["families"].items()}
    return dataclasses.replace(o, family=fam, family_materials=fmat, process_materials={})


def map_card(c):
    route = [{**s, "process": t} for s in c.process_route for t in ALIAS.get(s["process"], [s["process"]])]
    return dataclasses.replace(c, process_route=route)


def map_entry(e):
    if e.id.startswith("fam."):
        return e
    procs = list(dict.fromkeys(t for p in e.process for t in ALIAS.get(p, [p])))
    return dataclasses.replace(e, process=procs)


ONT = family_ontology()
K.load_ontology = lambda *a, **k: ONT                                     # learn.train / rank_card read these
K.load_cards = lambda *a, **k: {key: map_card(c) for key, c in _load_cards(*a, **k).items()}


def dedup(pairs, k=10):
    seen, out = set(), []
    for e, part in pairs:
        if e.mode not in seen:
            seen.add(e.mode); out.append((e, part))
        if len(out) == k:
            break
    return out


def lists_for(card, kb, src, model, k=10):
    pair = functools.partial(K.pair, ont=ONT)
    by = {e.id: e for e in kb}
    out = {"exact": [(by[h.entry_id], h.part) for h in
                     top_k_modes(rank(build(card, K.retrieve(card, kb), pair, src), lam=0), k)]}
    out["soft"] = dedup([(e, pair(e, card)[0]) for e, _ in K.retrieve_soft(card, kb, ONT, top=10_000)], k)
    out["exact+learned"] = dedup([(e, pair(e, card)[0]) for e, _ in L.rank_card(card, model, kb=kb, sources=src)], k)
    ents, X = L.featurise(card, kb, ONT, src)
    p = L.predict(np.array(model["weights"]), X) if len(ents) else np.zeros(0)
    out["learned"] = dedup([(ents[i], pair(ents[i], card)[0]) for i in np.argsort(-p)], k)
    return out


def main(k=10):
    fam_kb, fam_src = L.load_family()
    fam_of = {e.id: {ONT.family.get(p) for p in e.process} - {None} for e in fam_kb}
    print("family entries:", len(fam_kb))
    result = {}
    for test, train in (("mvtec_ad", "visa"), ("visa", "mvtec_ad")):
        blind_kb, blind_src = L.kb_for_test(test)
        blind_kb = [map_entry(e) for e in blind_kb]
        bases = {"family": (fam_kb, fam_src), "blind": (blind_kb, blind_src),
                 "family+blind": (fam_kb + blind_kb, {**blind_src, **fam_src})}
        gl = L.load_glosses(test)
        cards = K.load_cards(dataset=test)
        res = {"summary": {}, "per_product": defaultdict(dict), "ablation": {}}
        for name, (kb, src) in bases.items():
            model = L.train(train, kb=kb, sources=src)
            rows = defaultdict(list)
            for key, card in cards.items():
                labs = {l: v for l, v in gl[key].items() if v.get("gloss")}
                for m, lst in lists_for(card, kb, src, model, k).items():
                    s = score([L.proposal_text(e, part) for e, part in lst], labs, k)
                    rows[m].append(s)
                    res["per_product"][key][f"{name}/{m}"] = {"coverage": s["coverage"], "precision": s["precision"],
                                                              "missed": s["missed"], "list": [e.id for e, _ in lst]}
            res["summary"][name] = {m: {x: round(float(np.mean([r[x] for r in v])), 3) for x in ("coverage", "precision")}
                                    for m, v in rows.items()}
            if name == "family":
                fam_model = model
        # ablation: remove one family on the product's route at a time
        for key, card in cards.items():
            labs = {l: v for l, v in gl[key].items() if v.get("gloss")}
            base = res["per_product"][key]["family/exact+learned"]["coverage"]
            drops = {}
            for f in sorted(ONT.families(card.processes)):
                kb = [e for e in fam_kb if f not in fam_of[e.id]]
                lst = lists_for(card, kb, fam_src, fam_model, k)["exact+learned"]
                drops[f] = round(base - score([L.proposal_text(e, p) for e, p in lst], labs, k)["coverage"], 3)
            res["ablation"][key] = {"coverage": base, "drop_without": drops}
        res["per_product"] = dict(res["per_product"])
        result[test] = res
        print(f"\n== {test} (model trained on {train})")
        for name, s in res["summary"].items():
            print(f"  {name:13s}", "  ".join(f"{m} {v['coverage']:.3f}/{v['precision']:.3f}" for m, v in s.items()))
        print("  per product, family/exact+learned:",
              {kk: round(v["family/exact+learned"]["coverage"], 2) for kk, v in res["per_product"].items()})
        print("  ablation (coverage lost without each family):",
              {kk: {f: d for f, d in v["drop_without"].items() if d} for kk, v in res["ablation"].items()})
    out = K.DATA.parent / "docs" / "family_eval.json"
    out.write_text(json.dumps(result, indent=1), encoding="utf-8")
    print("\nwrote", out)


if __name__ == "__main__":
    main()
