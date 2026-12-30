from pathlib import Path
import json
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ASSETS = ROOT / "wzry_map_dataset-main/wzry_map_dataset-main/datas/小地图素材"
TEAMS = {"我方英雄": "我方", "敌方英雄": "敌方", "用户英雄": "自身"}


def read_image(path, flags=cv2.IMREAD_COLOR):
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"无法读取图片：{path}")
    return image


def save_image(path, image):
    path = Path(path)
    ok, data = cv2.imencode(path.suffix or ".png", image)
    if not ok:
        raise ValueError(f"无法保存图片：{path}")
    data.tofile(str(path))


class Recognizer:
    """Detect colored circular borders, then compare portrait interiors."""
    def __init__(self, assets=DEFAULT_ASSETS):
        folder = Path(assets) / "我方英雄"
        files = sorted(folder.glob("*.png"))
        if not files:
            raise FileNotFoundError(f"未找到英雄素材：{folder}")
        self.names = [p.stem for p in files]
        self.size = 32
        self.mask = np.zeros((self.size, self.size), np.uint8)
        cv2.circle(self.mask, (15, 15), 11, 1, -1)
        self.templates = []
        for file in files:
            icon = read_image(file, cv2.IMREAD_UNCHANGED)
            self.templates.append(self.features(icon[:, :, :3]))
        self.templates = np.stack(self.templates)

    def features(self, bgr):
        small = cv2.resize(bgr, (self.size, self.size), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (3, 3), 0.8)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB).astype(np.float32)
        values = lab[self.mask > 0]
        # Preserve chroma while allowing modest brightness changes.
        values[:, 0] -= values[:, 0].mean()
        values[:, 1:] -= 128
        values[:, 0] *= 0.8
        vector = values.reshape(-1)
        return vector / max(float(np.linalg.norm(vector)), 1e-6)

    def classify(self, crop, top=3):
        v = self.features(crop)
        scores = self.templates @ v
        order = np.argsort(scores)[::-1][:top]
        return [(self.names[i], float(scores[i])) for i in order]

    @staticmethod
    def color_masks(image):
        colors = {"我方": (234, 177, 106), "敌方": (85, 78, 250), "自身": (131, 198, 109)}
        img = image.astype(np.float32)
        return {team: np.clip(1 - np.linalg.norm(img - np.array(bgr, np.float32), axis=2) / 95, 0, 1)
                for team, bgr in colors.items()}


    def detect(self, image, min_radius=None, max_radius=None,
               min_score=0.70, min_margin=0.12, ring_threshold=0.40):
        h, w = image.shape[:2]
        if min(h, w) < 12:
            return []
        scale = 415.0 / max(h, w)
        work = cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))),
                          interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
        hh, ww = work.shape[:2]
        hue, sat, val = cv2.split(cv2.cvtColor(work, cv2.COLOR_BGR2HSV))
        valid = (sat > 45) & (val > 70)
        team_masks = [
            ((hue >= 85) & (hue <= 120) & valid).astype(np.float32),
            (((hue <= 12) | (hue >= 165)) & valid).astype(np.float32),
            ((hue >= 35) & (hue < 85) & valid).astype(np.float32),
        ]
        teams = list(TEAMS.values())
        lo = max(5, round(min_radius*scale)) if min_radius else max(6, round(min(hh, ww)*0.035))
        hi = max(lo, round(max_radius*scale)) if max_radius else max(lo, round(min(hh, ww)*0.082))
        radii = sorted(set(list(range(lo, hi+1, max(1, round(min(hh, ww)*0.005)))) + [hi]))
        proposals = []
        for r in radii:
            if 2*r+3 >= min(hh, ww):
                continue
            k = int(r*1.3)+1
            yy, xx = np.mgrid[-k:k+1, -k:k+1]
            dist = np.hypot(xx, yy)/r
            ring = ((dist >= .87) & (dist <= 1.03)).astype(np.float32)
            inner = ((dist >= .55) & (dist <= .76)).astype(np.float32)
            outer = ((dist >= 1.12) & (dist <= 1.28)).astype(np.float32)
            kernel = ring/ring.sum() - .2*inner/inner.sum() - .8*outer/outer.sum()
            for team, mask in zip(teams, team_masks):
                response = cv2.filter2D(mask, -1, kernel)
                peaks = (response >= ring_threshold) & (response >= cv2.dilate(response, np.ones((9,9), np.uint8)))
                ys, xs = np.where(peaks)
                for y, x in zip(ys, xs):
                    if x-r >= 0 and y-r >= 0 and x+r < ww and y+r < hh:
                        proposals.append((float(response[y,x]), int(x), int(y), r, team))
        # Grayscale circles also recover adjacent borders where annular peaks merge.
        gray = cv2.medianBlur(cv2.cvtColor(work, cv2.COLOR_BGR2GRAY), 5)
        circles = cv2.HoughCircles(gray, cv2.HOUGH_GRADIENT, 1, 22,
                                   param1=90, param2=24, minRadius=lo, maxRadius=hi)
        if circles is not None:
            for x0, y0, r0 in np.rint(circles[0]).astype(int):
                best = None
                for dy in (-4, -2, 0, 2, 4):
                    for dx in (-4, -2, 0, 2, 4):
                        x, y = x0+dx, y0+dy
                        for r in range(max(lo, r0-7), min(hi, r0+5)+1, 2):
                            if x-r < 0 or y-r < 0 or x+r >= ww or y+r >= hh:
                                continue
                            yy, xx = np.mgrid[-r:r+1, -r:r+1]
                            dist = np.hypot(xx, yy)/r
                            ring_mask = (dist >= .85) & (dist <= 1.02)
                            fractions = [float(mask[y-r:y+r+1, x-r:x+r+1][ring_mask].mean())
                                         for mask in team_masks]
                            ring = max(fractions)
                            if ring < .55:
                                continue
                            ranked = self.classify(work[y-r:y+r+1, x-r:x+r+1], 2)
                            quality = ranked[0][1] + .10*ring
                            if best is None or quality > best[0]:
                                best = (quality, ring, x, y, r, teams[fractions.index(ring)])
                if best:
                    proposals.append(best[1:])
        candidates = []
        for ring, x, y, r, team in sorted(proposals, reverse=True):
            crop = work[y-r:y+r+1, x-r:x+r+1]
            ranked = self.classify(crop)
            name, score = ranked[0]
            margin = score - ranked[1][1] if len(ranked) > 1 else 1.0
            if score < min_score or margin < min_margin:
                continue
            box = [max(0, round((x-r)/scale)), max(0, round((y-r)/scale)),
                   min(w, round((x+r+1)/scale)), min(h, round((y+r+1)/scale))]
            candidates.append(dict(name=name, team=team, score=score, margin=margin,
                                   ring=ring, box=box, top=ranked))
        candidates.sort(key=lambda d: d["score"] + .20*d["ring"], reverse=True)
        result = []
        for d in candidates:
            x1,y1,x2,y2 = d["box"]
            for old in result:
                a,b,c,e = old["box"]
                inter = max(0,min(x2,c)-max(x1,a))*max(0,min(y2,e)-max(y1,b))
                union = (x2-x1)*(y2-y1)+(c-a)*(e-b)-inter
                if inter/max(union,1) > .30:
                    break
            else:
                result.append(d)
        return sorted(result, key=lambda d: (d["box"][1], d["box"][0]))


def annotate(image, detections):
    pil = Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(pil)
    try:
        font = ImageFont.truetype("C:/Windows/Fonts/msyh.ttc", max(13, min(image.shape[:2]) // 35))
    except OSError:
        try:
            font = ImageFont.truetype("NotoSansCJK-Regular.ttc", 15)
        except OSError:
            font = ImageFont.load_default()
    colors = {"我方": "#55baff", "敌方": "#ff5151", "自身": "#67e68a"}
    for d in detections:
        x1, y1, x2, y2 = d["box"]
        color = colors[d["team"]]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=2)
        label = f'{d["name"]} {d["score"]:.2f}'
        bbox = draw.textbbox((0, 0), label, font=font)
        tw, th = bbox[2]+4, bbox[3]-bbox[1]+4
        tx = max(0, min(x1, pil.width-tw))
        ty = max(0, y1-th)
        draw.rectangle((tx, ty, tx+tw, ty+th), fill="#17202b")
        draw.text((tx+2, ty+2-bbox[1]), label, font=font, fill=color)
    return cv2.cvtColor(np.asarray(pil), cv2.COLOR_RGB2BGR)


def write_result(image, detections, output, offset=(0, 0)):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    save_image(output / "识别结果.png", annotate(image, detections))
    rows = []
    for d in detections:
        row = dict(d)
        x1, y1, x2, y2 = row["box"]
        row["original_box"] = [x1+offset[0], y1+offset[1], x2+offset[0], y2+offset[1]]
        rows.append(row)
    (output / "识别结果.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
