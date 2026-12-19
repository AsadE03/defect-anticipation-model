"""Two checks on the final list (product card entries + process-family entries), automatic matching, CPU.

Check 1, list length: is the mix better only because it is longer?
  own10        the product card top 10 (blind knowledge base, exact+learned, as rated)
  fam10        the process-family top 10 (as rated)
  mix          own10 + the family entries the mix keeps (anticipate.compose.mix), length L per product
  own_L        the product's own ranking extended to the same length L
  own+rand     own10 + as many random other entries of the same knowledge base (mean of 20 draws)
  own+famrand  own10 + as many random family entries, not chosen by the card (mean of 20 draws)
  mix5+5       own top 5 + family top 5, length 10, against own10 at equal length
Check 2, the card: does the card choose the right entries, or would the product name alone do?
  for each knowledge base (own, family): ranked with the card / ranked by the product name only (MiniLM similarity
  of the name to the entry text) / 10 random entries (mean of 20 draws).

    python scripts/kb_checks.py      writes docs/kb_checks.json and prints the tables
"""
import json
import random
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import family_eval as FE                                                   # noqa: E402  (family vocabulary)
from anticipate import compose as C, knowledge as K, learn as L            # noqa: E402
from anticipate.evaluate import embed, score                               # noqa: E402

DRAWS = 20


class original:
    """Own entries are ranked as in blind_comparison.py: original ontology and cards, not the family vocabulary."""
    def __enter__(self):
        self.o, self.c = K.load_ontology, K.load_cards
        K.load_ontology, K.load_cards = FE._load_ont, FE._load_cards

    def __exit__(self, *a):
        K.load_ontology, K.load_cards = self.o, self.c


def dedup(pairs, k):
    seen, out = set(), []
    for e, p in pairs:
        if e.mode not in seen:
            seen.add(e.mode); out.append((e, p))
        if len(out) == k:
            break
    return out


def sc(lst, labs, tau):
    ts = [L.proposal_text(e, p) for e, p in lst]
    return score(ts, labs, max(len(ts), 1), tau=tau)


def name_rank(name, kb, pair):
    ents = dedup([(e, None) for e in kb], 10_000)
    v = embed([name]); M = embed([f"{e.mode}: {e.visual_descriptors}" for e, _ in ents])
    return [(ents[i][0], pair(ents[i][0])) for i in np.argsort(-(M @ v[0]))]


def main():
    lists = json.loads((K.DATA.parent / "docs" / "raters_round2" / "lists.json").read_text(encoding="utf-8"))
    fam_kb, fam_src = L.load_family()
    out = {}
    for test, train in (("mvtec_ad", "visa"), ("visa", "mvtec_ad")):
        kb, src = L.kb_for_test(test)
        with original():
            own_model = L.train(train, kb=kb, sources=src)
            ocards = K.load_cards(dataset=test)
        by = {e.id: FE.map_entry(e) for e in kb}
        fby = {e.id: e for e in fam_kb}
        gl = L.load_glosses(test)
        rows = {}
        for key, card in K.load_cards(dataset=test).items():
            labs = {l: v for l, v in gl[key].items() if v.get("gloss")}
            pair = lambda e: K.pair(e, card, FE.ONT)[0]
            l = lists[test][key]
            own = [(by[i], pair(by[i])) for i in l["product"]]
            fam = [(fby[i], pair(fby[i])) for i in l["family_nocap"]]
            mix = [(e, pair(e)) for e, _ in C.mix([(e, None) for e, _ in own], [(e, None) for e, _ in fam])]
            n_add = len(mix) - len(own)
            with original():
                ranked = L.rank_card(ocards[key], own_model, kb=kb, sources=src)
            own_full = dedup([(by[e.id], pair(by[e.id])) for e, _ in ranked], 10_000)
            assert [e.id for e, _ in own_full[:10]] == l["product"], key
            name = re.sub(r"\d+$", "", key).replace("_", " ")
            rng = random.Random(7)
            rest = [e for e in dedup([(e, None) for e in by.values()], 10_000) if e[0].mode not in {x.mode for x, _ in own}]
            fam_all = dedup([(e, None) for e in fam_kb], 10_000)
            fam_rest = [e for e in fam_all if e[0].mode not in {x.mode for x, _ in own}]
            all_own = dedup([(e, None) for e in by.values()], 10_000)
            r = {}
            for tau in (0.5, 0.45):
                t = f"tau{tau}"
                d = {"own10": sc(own, labs, tau), "fam10": sc(fam, labs, tau), "mix": sc(mix, labs, tau),
                     "own_L": sc(own_full[:len(mix)], labs, tau),
                     "mix5+5": sc(own[:5] + [x for x in fam if x[0].mode not in {e.mode for e, _ in own[:5]}][:5], labs, tau),
                     "own_name": sc(name_rank(name, kb, pair)[:10], labs, tau),
                     "fam_name": sc(name_rank(name, fam_kb, pair)[:10], labs, tau)}
                for arm, pool, base, n in (("own+rand", rest, own, n_add), ("own+famrand", fam_rest, own, n_add),
                                           ("own_rand10", all_own, [], 10), ("fam_rand10", fam_all, [], 10)):
                    s = [sc(base + [(e, pair(e)) for e, _ in rng.sample(pool, min(n, len(pool)))], labs, tau)
                         for _ in range(DRAWS)]
                    d[arm] = {x: float(np.mean([v[x] for v in s])) for x in ("coverage", "precision")}
                r[t] = {a: {"coverage": v["coverage"], "precision": v["precision"]} for a, v in d.items()}
            r["length"] = {"own10": len(own), "fam10": len(fam), "mix": len(mix)}
            rows[key] = r
        summ = {}
        for t in ("tau0.5", "tau0.45"):
            summ[t] = {a: {x: round(float(np.mean([rows[k][t][a][x] for k in rows])), 3) for x in ("coverage", "precision")}
                       for a in rows[next(iter(rows))][t]}
        summ["mean_length"] = {a: round(float(np.mean([rows[k]["length"][a] for k in rows])), 1) for a in ("own10", "fam10", "mix")}
        out[test] = {"summary": summ, "per_product": rows}
        print(f"\n== {test}  lengths {summ['mean_length']}")
        for t in ("tau0.5", "tau0.45"):
            print(" ", t, "  ".join(f"{a} {v['coverage']:.3f}/{v['precision']:.3f}" for a, v in summ[t].items()))
    p = K.DATA.parent / "docs" / "kb_checks.json"
    p.write_text(json.dumps(out, indent=1), encoding="utf-8"); print("wrote", p)


if __name__ == "__main__":
    main()
