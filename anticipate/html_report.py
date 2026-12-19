"""Self-contained visual report of one run: scores, by-eye verdicts on renders and parts, spatial results, lists.

Images are embedded (JPEG, base64), so the HTML file can be sent on its own. Verdicts come from a YAML file written
by a person looking at the outputs (see docs/verdicts_example.yaml); without one, renders are shown as "not graded".
"""
from __future__ import annotations

import base64
import html
import io
import json
from pathlib import Path

import numpy as np
import yaml
from PIL import Image

from . import knowledge as K
from .evaluate import spatial

VERDICTS = {
    "good": ("good", "ok", "a visible defect of the named kind, inside the painted region"),
    "faint": ("faint", "part", "the right kind of defect, but weak or small enough to miss"),
    "none": ("nothing", "miss", "no visible change, or only a slight smoothing"),
    "wrong": ("wrong", "bad", "an artefact or a different kind of defect (stain for a gouge, blob for a hole)"),
}
PART_VERDICTS = {"good": ("right", "ok"), "partial": ("partly right", "part"), "object": ("whole object", "miss"),
                 "wrong": ("wrong", "bad")}

CSS = """:root{--bg:#f5f6f8;--card:#fff;--ink:#1a1f2b;--mute:#5b6474;--line:#dde1e8;--ok:#1d7a46;--part:#9a6a00;
--miss:#5b6474;--bad:#b03a2e;--tint:#eef3fa}
@media(prefers-color-scheme:dark){:root:not([data-theme=light]){--bg:#13161b;--card:#1c2027;--ink:#e6e9ee;
--mute:#9aa3b2;--line:#2e343e;--ok:#7fd69a;--part:#e7c06a;--miss:#9aa3b2;--bad:#f08a7e;--tint:#1e2a40}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,
Segoe UI,sans-serif}main{max-width:1400px;margin:0 auto;padding:16px}h1{font-size:24px;margin:8px 0}
h2{font-size:19px;margin:28px 0 8px;border-bottom:1px solid var(--line);padding-bottom:4px}h3{font-size:16px;margin:18px 0 6px}
p,ul{max-width:960px}.mute{color:var(--mute)}table{border-collapse:collapse;background:var(--card);margin:8px 0;
font-size:14px;width:100%;max-width:1100px}th,td{border:1px solid var(--line);padding:6px 8px;text-align:left;
vertical-align:top}th{background:var(--tint)}.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(330px,1fr));
gap:12px}.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:10px;font-size:13px}
.card img{width:100%;border-radius:4px;display:block}.pair{display:grid;grid-template-columns:1fr 1fr;gap:4px}
.pair span{font-size:11px;color:var(--mute)}.badge{font-size:11px;border-radius:10px;padding:1px 8px;color:#fff;
white-space:nowrap}.ok{background:var(--ok)}.part{background:var(--part)}.miss{background:var(--miss)}.bad{background:var(--bad)}
.card.ok,.card.part,.card.miss,.card.bad{background:var(--card)}.card.ok{box-shadow:inset 4px 0 0 var(--ok)}
.card.part{box-shadow:inset 4px 0 0 var(--part)}.card.miss{box-shadow:inset 4px 0 0 var(--miss)}
.card.bad{box-shadow:inset 4px 0 0 var(--bad)}.note{font-style:italic;margin:6px 0 0}.h{font-weight:600}
.small{font-size:12px}details{margin:6px 0}summary{cursor:pointer;color:var(--mute)}
.wide img{max-width:900px;width:100%}td.num{text-align:right;font-variant-numeric:tabular-nums}
nav a{margin-right:14px}@media(max-width:600px){main{padding:12px}table{font-size:12px}}"""


def _img(src, width=520, quality=82) -> str:
    im = src if isinstance(src, Image.Image) else Image.open(src)
    im = im.convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _zoom(good: Image.Image, rendered: Image.Image, region: np.ndarray, size=260):
    ys, xs = np.nonzero(region)
    if not len(ys):
        return good.resize((size, size)), rendered.resize((size, size))
    cy, cx = (ys.min() + ys.max()) // 2, (xs.min() + xs.max()) // 2
    s = int(max(np.ptp(ys), np.ptp(xs)) * 2.4) + 40
    box = (cx - s // 2, cy - s // 2, cx + s // 2, cy + s // 2)
    return good.crop(box).resize((size, size)), rendered.crop(box).resize((size, size))


def _badge(label, cls):
    return f'<span class="badge {cls}">{html.escape(label)}</span>'


def _pct(x):
    return "" if x is None else f"{100 * x:.1f}%"


def build(run: Path, out: Path, images: Path | None = None, verdicts: Path | None = None, title: str | None = None):
    run = Path(run)
    runs = run / "runs" if (run / "runs").is_dir() else run
    ev = json.loads((run / "evaluation.json").read_text()) if (run / "evaluation.json").exists() else None
    evn = json.loads((run / "evaluation_names.json").read_text()) if (run / "evaluation_names.json").exists() else None
    vd = yaml.safe_load(Path(verdicts).read_text(encoding="utf-8")) if verdicts else {}
    rv, pv = vd.get("renders", {}) or {}, vd.get("parts", {}) or {}
    glosses = yaml.safe_load((K.DATA / "glosses" / "mvtec_ad.yaml").read_text(encoding="utf-8"))
    products = sorted(p.name for p in runs.iterdir() if (p / "result.json").exists())
    H = [f"<!doctype html><html lang='en'><meta charset='utf-8'><meta name='viewport' "
         f"content='width=device-width,initial-scale=1'><title>{html.escape(title or 'R5 visual report')}</title>"
         f"<style>{CSS}</style><main>"]
    H.append(f"<h1>{html.escape(title or 'Defect anticipation: visual report')}</h1>")
    H.append("<p>For each MVTec AD object product, the prototype reads a metadata card (no defect words, no defect "
             "photos), retrieves the defect modes its manufacturing processes cause from a cited knowledge base, "
             "ranks them, finds the part each mode affects, and paints the visible ones into a good photo. This page "
             "shows every output of one run. Verdicts on renders and parts were made by eye; the scores are "
             "automatic and are a screening measure, not the final human adjudication.</p>")
    H.append("<nav><a href='#scores'>Scores</a><a href='#renders'>Renders</a><a href='#parts'>Parts</a>"
             "<a href='#spatial'>Locating defects</a><a href='#lists'>Ranked lists</a></nav>")
    if vd.get("findings"):
        H.append("<h2>Findings</h2><ul>" + "".join(f"<li>{html.escape(f)}</li>" for f in vd["findings"]) + "</ul>")

    # ---- scores
    H.append("<h2 id='scores'>Scores (top 10 per product, automatic matching to the benchmark labels)</h2>")
    if ev:
        names = {"prior": "Knowledge base only", "card_only": "KB + Qwen (card text)",
                 "full": "KB + Qwen (card and photos)", "mirage": "MIRAGE (published lists)"}
        H.append("<table><tr><th>Method</th><th>Coverage, full text</th><th>Precision, full text</th>"
                 "<th>Coverage, names only</th><th>Precision, names only</th></tr>")
        for a in ["prior", "card_only", "full", "mirage"]:
            s = ev["summary"].get(a); sn = (evn or {}).get("summary", {}).get(a, {})
            if s:
                H.append(f"<tr><td>{names[a]}</td><td class=num>{_pct(s['coverage'])}</td><td class=num>"
                         f"{_pct(s['precision'])}</td><td class=num>{_pct(sn.get('coverage'))}</td>"
                         f"<td class=num>{_pct(sn.get('precision'))}</td></tr>")
        H.append("</table><p class='mute small'>Coverage: share of a product's labelled defect types matched by at "
                 "least one of the 10 proposals. Precision: share of the 10 proposals that match some label. "
                 "Full text matches name plus description for every method; names only is stricter.</p>")
        H.append("<table><tr><th>Product</th><th>KB only</th><th>KB + Qwen (full)</th><th>MIRAGE</th>"
                 "<th>Labels missed by the full arm</th></tr>")
        for p in products:
            pp = ev["per_product"].get(p, {})
            H.append(f"<tr><td>{p}</td><td class=num>{_pct(pp.get('prior', {}).get('coverage'))}</td>"
                     f"<td class=num>{_pct(pp.get('full', {}).get('coverage'))}</td>"
                     f"<td class=num>{_pct(pp.get('mirage', {}).get('coverage'))}</td>"
                     f"<td>{html.escape(', '.join(pp.get('full', {}).get('missed', [])))}</td></tr>")
        H.append("</table>")

    # ---- renders
    cards, counts = [], {k: 0 for k in VERDICTS}
    for p in products:
        res = json.loads((runs / p / "result.json").read_text())
        hyps = {h.get("render"): h for h in res["arms"][res.get("final_arm", "full")]["top_k"] if h.get("render")}
        good = None
        if images is not None and (Path(images) / p / "good_0.png").exists():
            good = Image.open(Path(images) / p / "good_0.png").convert("RGB")
        for f in sorted((runs / p).glob("render_*_panel.png")):
            name = f.name.replace("_panel", ""); key = f"{p}/{name[:-4]}"
            rend = Image.open(runs / p / name).convert("RGB")
            reg = np.asarray(Image.open(runs / p / name.replace(".png", "_region.png")).convert("L")
                             .resize(rend.size)) > 0
            g = good.resize(rend.size) if good is not None else None
            v = (rv.get(key) or {}); verdict = v.get("verdict")
            if verdict in counts:
                counts[verdict] += 1
            label, cls, _ = VERDICTS.get(verdict, ("not graded", "miss", ""))
            h = hyps.get(name, {}); meta = h.get("render_meta") or {}
            body = [f"<div class='card {cls}'><div class='h'>{html.escape(p)}: {html.escape(h.get('mode', name))} "
                    f"on the {html.escape(h.get('part', '?'))} {_badge(label, cls)}</div>"]
            if g is not None:
                a, b = _zoom(g, rend, reg)
                body.append(f"<div class='pair'><div><img src='{_img(a, 260)}'><span>good, zoomed</span></div>"
                            f"<div><img src='{_img(b, 260)}'><span>rendered, zoomed</span></div></div>")
            body.append(f"<details><summary>full panel (good | region | rendered)</summary><img src='{_img(f, 900)}'>"
                        f"</details>")
            if meta.get("prompt"):
                tr = ", ".join(f"seed {t['seed']}: change {t['change']:.3f}"
                               + (f", CLIP {t['clip']:+.3f}" if t.get('clip') is not None else "")
                               for t in meta.get("tries", []))
                body.append(f"<div class='small mute'>prompt: {html.escape(meta['prompt'])}<br>tries: {tr}; kept seed "
                            f"{meta.get('chosen_seed')}</div>")
            elif h.get("prompt"):
                body.append(f"<div class='small mute'>prompt: {html.escape(h['prompt'])}</div>")
            if v.get("note"):
                body.append(f"<div class='note'>{html.escape(v['note'])}</div>")
            body.append("</div>")
            cards.append((list(VERDICTS).index(verdict) if verdict in VERDICTS else 9, "".join(body)))
    H.append("<h2 id='renders'>Renders, graded by eye</h2>")
    n = sum(counts.values())
    if n:
        H.append("<table><tr><th>Verdict</th><th>Meaning</th><th>Renders</th></tr>" + "".join(
            f"<tr><td>{_badge(VERDICTS[k][0], VERDICTS[k][1])}</td><td>{VERDICTS[k][2]}</td>"
            f"<td class=num>{c} of {n} ({100 * c / n:.0f}%)</td></tr>" for k, c in counts.items()) + "</table>")
    H.append("<p class='mute'>Each render paints the hypothesis's description into a small region sampled inside its "
             "predicted part of a good photo; everything outside the region is the original photo. Sorted from "
             "best to worst.</p><div class='grid'>" + "".join(c for _, c in sorted(cards, key=lambda t: t[0]))
             + "</div>")

    # ---- parts
    H.append("<h2 id='parts'>Part finding</h2><p class='mute'>Parts the final top 10 refers to, on a good photo. "
             "Source: the card's geometric layout (rings, bands or strips), the detector (Grounding DINO + SAM), "
             "or the whole object when neither applies.</p><div class='grid'>")
    for p in products:
        res = json.loads((runs / p / "result.json").read_text())
        rep = res.get("regions", {})
        v = pv.get(p) or {}; lab, cls = PART_VERDICTS.get(v.get("verdict"), ("not graded", "miss"))
        src = "".join(f"<li>{html.escape(k)}: {html.escape(r.get('source') or ('whole object (' + str(r.get('reason')) + ')'))}</li>"
                      for k, r in rep.items() if k != "object")
        img = runs / p / "parts_overlay.png"
        H.append(f"<div class='card {cls}'><div class='h'>{p} {_badge(lab, cls)}</div>"
                 + (f"<img src='{_img(img, 420)}'>" if img.exists() else "")
                 + f"<ul class='small'>{src}</ul>"
                 + (f"<div class='note'>{html.escape(v['note'])}</div>" if v.get("note") else "") + "</div>")
    H.append("</div>")

    # ---- spatial
    H.append("<h2 id='spatial'>Locating real defects</h2><p class='mute'>On real defect photos, the share of each "
             "labelled defect inside the predicted part (SP) and the lift: SP divided by the part's share of the "
             "photo, so 1 is chance. The matched part is the part of the hypothesis that matched the label; the "
             "label's own part is the part named in the label glosses, fixed before scoring. Two example photos per "
             "label: parts tinted, the real defect outlined in red.</p>")
    H.append("<table><tr><th>Product</th><th>Label</th><th>Matched part</th><th>Lift</th><th>Whole object lift</th>"
             "<th>Label's own part</th><th>Lift</th><th></th></tr>")
    examples = []
    for p in products:
        st_f = runs / p / "spatial_stats.json"
        if not st_f.exists():
            continue
        st = json.loads(st_f.read_text())
        sp_full = (ev or {}).get("per_product", {}).get(p, {}).get("full", {}).get("spatial", {})
        for lab_name, parts in st.items():
            m = sp_full.get(lab_name, {})
            obj = spatial(parts.get("object", []))
            own = (glosses.get(p, {}).get(lab_name) or {}).get("part")
            ow = spatial(parts.get(own, [])) if own in parts else {"lift": None}
            best = max([x for x in (m.get("lift"), ow.get("lift")) if x is not None], default=None)
            if best is None or obj.get("lift") is None:
                bd = _badge("no layout or not matched", "miss")
            elif best > 1.1 * obj["lift"]:
                bd = _badge("part beats object", "ok")
            elif best >= 0.9 * obj["lift"]:
                bd = _badge("same as object", "part")
            else:
                bd = _badge("part misses it", "bad")
            fmt = lambda x: "" if x is None else f"{x:.2f}"
            H.append(f"<tr><td>{p}</td><td>{lab_name}</td><td>{html.escape(m.get('part', ''))}</td>"
                     f"<td class=num>{fmt(m.get('lift'))}</td><td class=num>{fmt(obj.get('lift'))}</td>"
                     f"<td>{html.escape(own or '')}</td><td class=num>{fmt(ow.get('lift'))}</td><td>{bd}</td></tr>")
            for j in range(2):
                f = runs / p / f"spatial_{lab_name}_{j}.png"
                if f.exists():
                    examples.append(f"<div class='card'><div class='h small'>{p}: {lab_name} {bd}</div>"
                                    f"<img src='{_img(f, 330)}'></div>")
    H.append("</table><details><summary>example photos (" + str(len(examples)) + ")</summary><div class='grid'>"
             + "".join(examples) + "</div></details>")

    # ---- ranked lists
    H.append("<h2 id='lists'>Ranked lists</h2><p class='mute'>The final top 10 for each product, camera-visible "
             "modes first. A label is shown where the automatic matching paired the mode with a benchmark label.</p>")
    for p in products:
        res = json.loads((runs / p / "result.json").read_text())
        arm = res.get("final_arm", "full"); top = res["arms"][arm]["top_k"]
        pairs = (ev or {}).get("per_product", {}).get(p, {}).get(arm, {}).get("pairs", [])
        lab = {}
        for txt, l in pairs:
            lab.setdefault(txt.split(":")[0].strip(), []).append(l)
        rows = "".join(
            f"<tr><td class=num>{i + 1}</td><td>{html.escape(h['mode'])}</td><td>{html.escape(h['part'])}</td>"
            f"<td>{'camera' if h['detectability'] == 'visible_as_configured' else 'other test'}</td>"
            f"<td>{html.escape(h['source'])}</td><td>{', '.join(sorted(set(lab.get(h['mode'], []))))}</td></tr>"
            for i, h in enumerate(top))
        missed = (ev or {}).get("per_product", {}).get(p, {}).get(arm, {}).get("missed", [])
        H.append(f"<h3>{p}</h3><table><tr><th>#</th><th>Defect mode</th><th>Part</th><th>Lane</th><th>Source</th>"
                 f"<th>Matched label</th></tr>{rows}</table>"
                 + (f"<p class='small'>Missed labels: {html.escape(', '.join(missed))}</p>" if missed else ""))
    H.append("</main></html>")
    Path(out).write_text("\n".join(H), encoding="utf-8")
    return out
