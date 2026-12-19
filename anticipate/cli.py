"""Command-line interface: `anticipate <command>`. Run `anticipate -h` for help."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import knowledge as K


def cmd_validate(a):
    kb, cards, src = K.load_kb(), K.load_cards(), K.load_sources()
    problems = K.validate(kb, cards, src, K.load_ontology())
    print(f"{len(kb)} knowledge-base entries, {len(cards)} cards, {len(src)} sources")
    for p in problems:
        print("PROBLEM:", p)
    print("frozen and unchanged" if K.check_frozen() else "not frozen, or changed since the freeze")
    return 1 if problems else 0


def cmd_freeze(a):
    if K.validate(K.load_kb(), K.load_cards(), K.load_sources(), K.load_ontology()):
        print("refusing to freeze: run `anticipate validate` and fix the problems first"); return 1
    print("frozen, sha256 =", K.freeze()["sha256"]); return 0


def cmd_retrieve(a):
    kb, cards, src = K.load_kb(), K.load_cards(), K.load_sources()
    card = cards[a.product]
    from .rank import build, rank, top_k_modes
    ranked = rank(build(card, K.retrieve(card, kb), K.pair, src), lam=0.0)
    for i, h in enumerate(top_k_modes(ranked, a.k), 1):
        print(f"{i:>2}. {h.mode:<40} part: {h.part:<14} class: {h.render_class:<13} lane: {h.detectability}"
              f"   [{src[h.source]['cite'][:48]}]")
    return 0


def cmd_run(a):
    from .pipeline import regions_and_render, run_product, spatial_stats
    imgs = {key: sorted(q for q in Path(a.images, key).iterdir() if q.suffix.lower() in (".png", ".jpg", ".jpeg"))
            for key in a.products}
    # phase 1: ranking (the vision-language model alone on the GPU)
    ranker = None
    if not a.no_vlm:
        from .rank import VLMRanker
        ranker = VLMRanker(a.vlm)
    for key in a.products:
        res = run_product(key, imgs[key], Path(a.out, key), k=a.k, ranker=ranker)
        arm = "full" if ranker else "prior"
        print(f"== {key}: top 5 ({arm}):", [h["mode"] for h in res["arms"][arm]["top_k"][:5]], flush=True)
    if ranker is not None:
        import gc, torch
        del ranker; gc.collect(); torch.cuda.empty_cache()
    if a.no_regions:
        return 0
    # phase 2: part finding, rendering and spatial statistics
    from .regions import PartFinder
    finder = PartFinder(sam=a.sam)
    inpainter = None
    if a.render:
        from .render import Inpainter
        try:
            inpainter = Inpainter(lora=a.lora, lora_scale=a.lora_scale)
            print("   inpainting with", inpainter.name, flush=True)
        except RuntimeError as e:
            print("!! rendering skipped:", e, flush=True)
    placer = None
    if a.placer and inpainter is not None:
        from .pairing import Features, load
        placer = (load(Path(a.placer)), Features())
        print("   placement from", a.placer, flush=True)
    done = []
    for key in a.products:
        try:
            res = regions_and_render(key, imgs[key], Path(a.out, key), finder, inpainter, n_render=a.n_render,
                                     n_variants=a.variants, n_tries=a.tries, placer=placer)
        except Exception as e:          # noqa: BLE001 - one product failing should not stop the others
            print(f"!! {key}: phase 2 failed: {type(e).__name__}: {e}", flush=True); continue
        done.append(key)
        print(f"== {key}: parts", {p: v.get("reason") or "ok" for p, v in res["regions"].items()}, flush=True)
        if a.benchmark:
            parts = sorted({h["part"] for h in res["arms"][res["final_arm"]]["top_k"]})
            spatial_stats(key, Path(a.benchmark), parts, finder, Path(a.out, key), limit=a.limit,
                          good_dir=Path(imgs[key][0]).parent, dataset=a.dataset, n_good=a.n_good)
    # phase 3: the vision-language model checks every render try (alone on the GPU again)
    if inpainter is not None and not a.no_verify:
        import gc, torch
        del inpainter, finder; gc.collect(); torch.cuda.empty_cache()
        from .pipeline import verify_renders
        from .verify import Verifier
        verifier = Verifier(a.vlm)
        for key in done:
            res = verify_renders(key, imgs[key], Path(a.out, key), verifier)
            st = [h["render_meta"]["status"] for h in res["arms"][res["final_arm"]]["top_k"] if h.get("render_meta")]
            print(f"== {key}: renders", st, flush=True)
    from .visualize import summary_sheet
    for key in done:
        print("   summary sheet:", summary_sheet(Path(a.out, key)), flush=True)
    return 0


def cmd_evaluate(a):
    from .report import evaluate_runs
    print(json.dumps(evaluate_runs(Path(a.runs), a.k, a.mirage, a.text), indent=1))
    return 0


def cmd_html(a):
    from .html_report import build
    print(build(Path(a.run), Path(a.out), Path(a.images) if a.images else None,
                Path(a.verdicts) if a.verdicts else None, a.title))
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(prog="anticipate", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("validate", help="check the knowledge base and cards").set_defaults(fn=cmd_validate)
    sub.add_parser("freeze", help="hash the knowledge base and cards").set_defaults(fn=cmd_freeze)
    r = sub.add_parser("retrieve", help="list candidate defects for a product (CPU only, no model)")
    r.add_argument("product"); r.add_argument("-k", type=int, default=10); r.set_defaults(fn=cmd_retrieve)
    x = sub.add_parser("run", help="full pipeline (GPU recommended)")
    x.add_argument("products", nargs="+"); x.add_argument("--images", required=True, help="<dir>/<product>/*.png good photos")
    x.add_argument("--out", default="runs"); x.add_argument("-k", type=int, default=10)
    x.add_argument("--vlm", default="Qwen/Qwen2.5-VL-7B-Instruct"); x.add_argument("--sam", default="facebook/sam-vit-huge")
    x.add_argument("--no-vlm", action="store_true"); x.add_argument("--no-regions", action="store_true")
    x.add_argument("--render", action="store_true")
    x.add_argument("--n-render", type=int, default=3, help="hypotheses rendered per product")
    x.add_argument("--variants", type=int, default=3, help="regions per hypothesis (placement, size, severity)")
    x.add_argument("--tries", type=int, default=3, help="seeds per region")
    x.add_argument("--no-verify", action="store_true", help="keep the try with the largest change, no VLM check")
    x.add_argument("--placer", help="placement model trained on the other dataset (scripts/train_pairing.py)")
    x.add_argument("--lora", help="defect LoRA trained on the other dataset (python -m anticipate.train_lora)")
    x.add_argument("--lora-scale", type=float, default=1.0)
    x.add_argument("--benchmark", help="benchmark root (MVTec AD or VisA layout), for spatial and measurement scores")
    x.add_argument("--dataset", default="mvtec_ad", choices=["mvtec_ad", "visa"], help="layout of --benchmark")
    x.add_argument("--n-good", type=int, default=20, help="good training photos measured for the normal ranges")
    x.add_argument("--limit", type=int, default=8, help="test images per labelled type for spatial scores")
    x.set_defaults(fn=cmd_run)
    h = sub.add_parser("html", help="self-contained visual report of a run (scores, renders, parts, lists)")
    h.add_argument("run", help="folder with runs/ (or the runs folder) and evaluation.json")
    h.add_argument("--images", help="<dir>/<product>/good_0.png, for zoomed before/after crops")
    h.add_argument("--verdicts", help="YAML of by-eye verdicts (see docs/verdicts_example.yaml)")
    h.add_argument("--title"); h.add_argument("--out", default="report.html"); h.set_defaults(fn=cmd_html)
    e = sub.add_parser("evaluate", help="score runs against MVTec AD labels")
    e.add_argument("runs"); e.add_argument("-k", type=int, default=10)
    e.add_argument("--mirage", help="MIRAGE generation_tracking.csv, to score it on the same footing")
    e.add_argument("--text", choices=["full", "name"], default="full", help="match on names only, or with descriptions")
    e.set_defaults(fn=cmd_evaluate)
    a = ap.parse_args(argv)
    sys.exit(a.fn(a))


if __name__ == "__main__":
    main()
