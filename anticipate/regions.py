"""Stage B: find the parts named on a card in a photo (Grounding DINO for boxes, SAM for outlines).

R3 showed that part names on their own often return the whole object. So the object is found first, each part is
searched for inside the object's box, and a part mask is accepted only if it is clearly smaller than the object
and different from the other parts. Otherwise the part falls back to the whole-object mask and is flagged.
"""
from __future__ import annotations

import numpy as np
from PIL import Image


class PartFinder:
    def __init__(self, device: str | None = None, sam: str = "facebook/sam-vit-huge",
                 detector: str = "IDEA-Research/grounding-dino-base", box_threshold: float = 0.25):
        import torch
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor, SamModel, SamProcessor
        self.torch = torch
        self.dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.gp = AutoProcessor.from_pretrained(detector)
        self.gd = AutoModelForZeroShotObjectDetection.from_pretrained(detector).to(self.dev)
        self.sp = SamProcessor.from_pretrained(sam)
        self.sam = SamModel.from_pretrained(sam).to(self.dev)
        self.thr = box_threshold

    def _detect(self, img: Image.Image, text: str):
        inp = self.gp(images=img, text=text, return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            out = self.gd(**inp)
        W, H = img.size
        det = self.gp.post_process_grounded_object_detection(out, inp.input_ids, threshold=self.thr,
                                                             text_threshold=self.thr, target_sizes=[(H, W)])[0]
        if len(det["boxes"]) == 0:
            return None, 0.0
        i = int(det["scores"].argmax())
        return [float(v) for v in det["boxes"][i].tolist()], float(det["scores"][i])

    def _segment(self, img: Image.Image, box) -> np.ndarray:
        si = self.sp(img, input_boxes=[[box]], return_tensors="pt").to(self.dev)
        with self.torch.no_grad():
            so = self.sam(**si, multimask_output=False)
        m = self.sp.image_processor.post_process_masks(so.pred_masks.cpu(), si["original_sizes"].cpu(),
                                                       si["reshaped_input_sizes"].cpu())[0][0, 0].numpy()
        return m > 0

    @staticmethod
    def layout_mask(obj: np.ndarray, band, kind: str = "axial") -> np.ndarray:
        """The part of the object given by the card's geometric layout.

        axial:  slice between two fractions of the long axis, measured from the wider end (screw, transistor).
        radial: ring between two fractions of the distance from the centre to the outline, in the object's own
                principal axes so that ellipses (a tablet) work like circles (bottle mouth, nut).
        across: columns between two fractions of the frame passed in, left to right (zipper teeth down the middle).
        down:   rows between two fractions of the object's box, top to bottom (a component whose body is always
                at the top of the photo and whose legs spread as wide as the body, so the wider end is unreliable).
        A band can also be a list of [start, end] pairs, whose union is returned.
        """
        if band and isinstance(band[0], (list, tuple)):
            out = np.zeros_like(obj)
            for b in band:
                out |= PartFinder.layout_mask(obj, b, kind)
            return out
        ys, xs = np.nonzero(obj)
        if len(ys) < 10:
            return obj
        out = np.zeros_like(obj)
        if kind == "across":
            f = (xs - xs.min()) / max(xs.max() - xs.min(), 1)
        elif kind == "down":
            f = (ys - ys.min()) / max(ys.max() - ys.min(), 1)
        else:
            pts = np.stack([xs, ys], 1).astype(float); c = pts.mean(0)
            _, sv, vt = np.linalg.svd(pts - c, full_matrices=False)
            t = (pts - c) @ vt[0]; s = (pts - c) @ vt[1]
            if kind == "radial":
                r = np.hypot(t / max(sv[0], 1e-6), s / max(sv[1], 1e-6))
                f = r / max(np.percentile(r, 99.5), 1e-6)
            else:
                w = np.abs(s); lo, hi = t.min(), t.max()
                # orient the axis so that 0 is the wider end
                if w[t > lo + 0.85 * (hi - lo)].mean() > w[t < lo + 0.15 * (hi - lo)].mean():
                    t = -t; lo, hi = t.min(), t.max()
                f = (t - lo) / max(hi - lo, 1e-6)
        sel = (f >= band[0]) & (f <= band[1])
        out[ys[sel], xs[sel]] = True
        return out

    @staticmethod
    def marks_mask(marks: dict, part: str, obj: np.ndarray, img: Image.Image | None = None) -> np.ndarray:
        """Carry a part marked on a good photo over to this photo.

        Each pixel of this photo is mapped back to the marked photo and tested against the part's shapes there, so
        nothing is rasterised at the marked photo's resolution. With several marked views ('views'), the view whose
        photo this one resembles most is used. Alignment:
          image    - same framing, scale with the photo;
          register - same framing, shifted (cross-correlation of blurred photos);
          object   - follow the object's position, size and rotation (its principal axes); when the object could be
                     either way round, the orientation whose mapped marked photo matches this photo best is kept.
        """
        marks = _pick_view(marks, img)
        H, W = obj.shape
        RW, RH = marks.get("size", [W, H])
        yy, xx = np.mgrid[:H, :W].astype(np.float32)
        if marks.get("align") == "object" and obj.sum() > 20:
            u, v = _object_map(marks, obj, img, xx, yy)
            keep = obj
        elif marks.get("align") == "register" and marks.get("_ref") is not None and img is not None:
            dy, dx = _shift(np.asarray(img.convert("L").resize((W, H)), np.float32),
                            np.asarray(Image.fromarray(marks["_ref"]).convert("L").resize((W, H)), np.float32))
            u, v, keep = (xx - dx) * RW / W, (yy - dy) * RH / H, np.ones_like(obj)
        else:
            u, v, keep = xx * RW / W, yy * RH / H, np.ones_like(obj)
        spec = marks["parts"][part] if part != "object" else marks["object"]
        return _part(spec, marks, u, v) & keep

    def find(self, img: Image.Image, object_name: str, parts: list[str], max_part_frac: float = 0.8,
             max_overlap: float = 0.8, layout: dict | None = None,
             layout_kind: str = "axial", marks: dict | None = None) -> dict:
        """Return {"object": mask, part: mask, ...} and a report of which parts fell back to the whole object."""
        W, H = img.size
        obox, oscore = self._detect(img, object_name + ".")
        obj = self._segment(img, obox) if obox else np.ones((H, W), bool)
        masks, report = {"object": obj}, {"object": {"score": round(oscore, 3), "area": round(float(obj.mean()), 4)}}
        # an "across" layout describes strips of the whole photo (a zipper chain with its tapes), not of the object
        frame = np.ones((H, W), bool) if layout_kind == "across" else obj
        for part in parts:
            if part in ("whole part", "core arrangement"):
                masks[part] = obj; report[part] = {"fallback": True, "reason": "whole-object feature"}; continue
            if marks and part in _mark_parts(marks):
                # parts marked once on a good photo come first (cable cores, capsule cap and print, brush head)
                m = self.marks_mask(marks, part, obj, img)
                masks[part] = m
                report[part] = {"fallback": False, "reason": None, "source": f"marked photo ({marks.get('align', 'image')})",
                                "area": round(float(m.mean()), 4)}
                continue
            if layout and part in layout:
                # The card's layout comes first: on the first GPU runs the detector returned object-sized or wrong
                # boxes (the transistor body for "leads") that the size and overlap checks did not always catch.
                m = self.layout_mask(frame, layout[part], layout_kind)
                masks[part] = m
                report[part] = {"fallback": False, "reason": None, "source": f"card layout ({layout_kind})",
                                "area": round(float(m.mean()), 4)}
                continue
            # search inside the object's box, phrased as a part of the object
            crop_box = obox or [0, 0, W, H]
            x0, y0, x1, y1 = [int(v) for v in crop_box]
            crop = img.crop((x0, y0, x1, y1))
            box, score = self._detect(crop, f"{part} of the {object_name}.")
            reason = None
            if box is None:
                m, reason = obj, "not found"
            else:
                box = [box[0] + x0, box[1] + y0, box[2] + x0, box[3] + y0]
                m = self._segment(img, box) & obj
                if m.sum() == 0 or m.sum() > max_part_frac * obj.sum():
                    m, reason = obj, "part not smaller than the object"
            for other, om in masks.items():
                if other != "object" and reason is None:
                    iou = (m & om).sum() / max((m | om).sum(), 1)
                    if iou > max_overlap:
                        m, reason = obj, f"same region as {other}"; break
            masks[part] = m
            report[part] = {"fallback": reason is not None, "reason": reason, "score": round(score, 3),
                            "area": round(float(m.mean()), 4), "source": "detector" if reason is None else "object"}
        return {"masks": masks, "report": report}


def _mark_parts(marks: dict) -> set:
    return set(marks.get("parts", {})) | {p for v in marks.get("views", []) for p in v.get("parts", {})}


def _pick_view(marks: dict, img: Image.Image | None) -> dict:
    """With several marked views, the one whose (blurred) photo correlates best with this photo."""
    views = marks.get("views")
    if not views:
        return marks
    if img is None or not any(v.get("_ref") is not None for v in views):
        return views[0]
    from scipy import ndimage
    g = ndimage.gaussian_filter(np.asarray(img.convert("L").resize((128, 128)), np.float32), 3)
    g = (g - g.mean()) / (g.std() + 1e-6)
    def score(v):
        if v.get("_ref") is None:
            return -np.inf
        r = ndimage.gaussian_filter(np.asarray(Image.fromarray(v["_ref"]).convert("L").resize((128, 128)), np.float32), 3)
        r = (r - r.mean()) / (r.std() + 1e-6)
        return float((g * r).mean())
    return max(views, key=score)


def _axes(mask: np.ndarray):
    ys, xs = np.nonzero(mask)
    pts = np.stack([xs, ys], 1).astype(np.float32); c = pts.mean(0)
    _, sv, vt = np.linalg.svd(pts - c, full_matrices=False)
    t = (pts - c) @ vt.T
    return c, vt, t.std(0) + 1e-6, sv


def _object_map(marks: dict, obj: np.ndarray, img, xx, yy):
    """Map this photo's pixels into the marked photo by matching the objects' centres, principal axes and spread."""
    RW, RH = marks.get("size", obj.shape[::-1])
    ry, rx = np.mgrid[:RH, :RW].astype(np.float32)
    ref_obj = _part(marks["object"], marks, rx, ry)
    cr, er, sr, svr = _axes(ref_obj); ct, et, st, svt = _axes(obj)
    elongated = svr[0] > 1.2 * svr[1] and svt[0] > 1.2 * svt[1]
    if not elongated:       # round: no reliable axis, match position and size only
        er = et = np.eye(2, dtype=np.float32)
        sr = np.array([np.sqrt(ref_obj.sum()), np.sqrt(ref_obj.sum())]); st = np.array([np.sqrt(obj.sum())] * 2)
    # an axis's sign is arbitrary: start from the same left-right sense as the marked photo
    if et[0, 0] * er[0, 0] < 0:
        et = et * np.array([[-1], [1]], np.float32)
    if np.linalg.det(et) * np.linalg.det(er) < 0:
        et = et * np.array([[1], [-1]], np.float32)
    P = np.stack([xx - ct[0], yy - ct[1]], -1)
    def mapped(sign):
        a = (P @ et[0]) * sr[0] / st[0] * sign; b = (P @ et[1]) * sr[1] / st[1] * sign
        return cr[0] + a * er[0, 0] + b * er[1, 0], cr[1] + a * er[0, 1] + b * er[1, 1]
    u, v = mapped(1.0)
    ref = marks.get("_ref")
    if elongated and ref is not None and img is not None:
        # the object could be the other way round: keep the orientation whose marked photo matches this one best
        g = np.asarray(img.convert("L").resize(obj.shape[::-1]), np.float32)
        R = np.asarray(Image.fromarray(ref).convert("L").resize((RW, RH)), np.float32)
        def match(uv):
            uu = np.clip(uv[0][obj].round().astype(int), 0, RW - 1); vv = np.clip(uv[1][obj].round().astype(int), 0, RH - 1)
            return np.corrcoef(g[obj], R[vv, uu])[0, 1]
        flipped = mapped(-1.0)
        if match(flipped) > match((u, v)):
            u, v = flipped
    return u, v


def _shift(target: np.ndarray, ref: np.ndarray, max_frac: float = 0.25, blur: float = 6.0):
    """(dy, dx) that moves the reference photo onto the target.

    Cross-correlation of heavily blurred photos, so the match follows the product's overall shape. Phase correlation
    was tried first and locked onto fine texture (cable strands), giving shifts of 20 to 90 pixels for a cable that
    moves 1 to 4.
    """
    from scipy import ndimage
    a = ndimage.gaussian_filter(target, blur); b = ndimage.gaussian_filter(ref, blur)
    a = a - a.mean(); b = b - b.mean()
    r = np.fft.ifft2(np.fft.fft2(a) * np.conj(np.fft.fft2(b))).real
    dy, dx = np.unravel_index(np.argmax(r), r.shape)
    H, W = r.shape
    dy = dy - H if dy > H // 2 else dy; dx = dx - W if dx > W // 2 else dx
    if abs(dy) > max_frac * H or abs(dx) > max_frac * W:
        return 0, 0
    return int(dy), int(dx)


def _shape(sh: dict, marks: dict, u, v):
    if "circle" in sh:
        cx, cy, r = sh["circle"]; return (u - cx) ** 2 + (v - cy) ** 2 <= r * r
    if "ellipse" in sh:
        cx, cy, rx, ry = sh["ellipse"]; return ((u - cx) / rx) ** 2 + ((v - cy) / ry) ** 2 <= 1
    if "box" in sh:
        x0, y0, x1, y1 = sh["box"]; return (u >= x0) & (u <= x1) & (v >= y0) & (v <= y1)
    if "part" in sh:
        name = sh["part"]
        return _part(marks["object"] if name == "object" else marks["parts"][name], marks, u, v)
    raise ValueError(f"unknown mark shape {sh}")


def _shapes_mask(shapes, marks, u, v, bbox_only=False):
    if bbox_only:     # bounding box of a list of plain shapes, in marked-photo pixels
        xs, ys = [], []
        for sh in shapes:
            if "circle" in sh:
                cx, cy, r = sh["circle"]; xs += [cx - r, cx + r]; ys += [cy - r, cy + r]
            elif "ellipse" in sh:
                cx, cy, rx, ry = sh["ellipse"]; xs += [cx - rx, cx + rx]; ys += [cy - ry, cy + ry]
            elif "box" in sh:
                xs += sh["box"][0::2]; ys += sh["box"][1::2]
        return min(xs), min(ys), max(xs), max(ys)
    out = np.zeros(u.shape, bool)
    for sh in shapes:
        out |= _shape(sh, marks, u, v)
    return out


def _part(spec, marks, u, v):
    if isinstance(spec, list):
        return _shapes_mask(spec, marks, u, v)
    m = _shapes_mask(spec["shapes"], marks, u, v)
    if spec.get("and"):
        m &= _shapes_mask(spec["and"], marks, u, v)
    if spec.get("minus"):
        m &= ~_shapes_mask(spec["minus"], marks, u, v)
    return m
