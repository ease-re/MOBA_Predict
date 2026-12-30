from collections import deque
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import metadata
import math
import cv2
import numpy as np
from hero_recognizer.core import Recognizer


class HeroMatcher:
    def __init__(self, device="auto"):
        self.base = Recognizer()
        self.device = "CPU"
        self.torch = None
        self.tensor = None
        if device != "cpu":
            try:
                try:
                    version = metadata.version("torch")
                except metadata.PackageNotFoundError:
                    version = ""
                if not version or "+cpu" in version.lower():
                    if device == "cuda":
                        raise RuntimeError("未安装支持 CUDA 的 PyTorch。")
                    return
                import torch
                if torch.cuda.is_available():
                    self.tensor = torch.as_tensor(self.base.templates, device="cuda")
                    self.torch = torch
                    self.device = torch.cuda.get_device_name(0)
                elif device == "cuda":
                    raise RuntimeError("CUDA 不可用。当前 PyTorch 可能是 CPU 版。")
            except (ImportError, RuntimeError, OSError) as exc:
                if device == "cuda":
                    raise RuntimeError("无法启用 CUDA：" + str(exc)) from exc

    def match(self, crops):
        if not crops:
            return []
        vectors = np.stack([self.base.features(crop) for crop in crops]).astype(np.float32)
        if self.tensor is not None:
            with self.torch.inference_mode():
                scores = (self.torch.as_tensor(vectors, device="cuda") @ self.tensor.T).cpu().numpy()
        else:
            scores = np.einsum("nd,md->nm", vectors, self.base.templates, optimize=False)
        results = []
        for row in scores:
            ids = np.argsort(row)[-2:][::-1]
            results.append((self.base.names[ids[0]], float(row[ids[0]]),
                            float(row[ids[0]]-row[ids[1]])))
        return results


@lru_cache(maxsize=64)
def ring_offsets(r):
    angles = np.linspace(0, 2*np.pi, 64, endpoint=False)
    return np.rint(np.cos(angles)*r*.94).astype(int), np.rint(np.sin(angles)*r*.94).astype(int)


class Detector:
    def __init__(self, matcher):
        self.matcher = matcher

    @staticmethod
    def masks(image):
        h,s,v = cv2.split(cv2.cvtColor(image, cv2.COLOR_BGR2HSV))
        valid = (s > 45) & (v > 70)
        return [((h >= 85)&(h <= 120)&valid),
                (((h <= 12)|(h >= 165))&valid),
                ((h >= 35)&(h < 85)&valid)]

    @staticmethod
    def ring(masks, x, y, r):
        dx,dy = ring_offsets(r)
        xx,yy = x+dx,y+dy
        h,w = masks[0].shape
        if xx.min()<0 or yy.min()<0 or xx.max()>=w or yy.max()>=h:
            return 0.0, 0
        fractions = [float(m[yy,xx].mean()) for m in masks]
        i = int(np.argmax(fractions))
        return fractions[i], i

    def detect(self, image):
        h,w = image.shape[:2]
        lo,hi = max(7,round(min(h,w)*.035)), max(8,round(min(h,w)*.082))
        masks = self.masks(image)
        gray = cv2.medianBlur(cv2.cvtColor(image,cv2.COLOR_BGR2GRAY),5)
        circles = cv2.HoughCircles(gray,cv2.HOUGH_GRADIENT,1,max(12,lo),
                                   param1=90,param2=24,minRadius=lo,maxRadius=hi)
        seeds = [] if circles is None else [tuple(map(int,c)) for c in np.rint(circles[0])]
        # Recover well-defined colored rings that Hough misses.
        for mask in masks:
            binary = cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_CLOSE,
                                      np.ones((3,3),np.uint8))
            contours,_ = cv2.findContours(binary,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x,y,bw,bh = cv2.boundingRect(contour)
                if 2*lo <= min(bw,bh) and max(bw,bh) <= 2*hi+4 and .75 <= bw/bh <= 1.33:
                    seeds.append((x+bw//2,y+bh//2,round((bw+bh)/4)))
        teams = ("我方","敌方","自身")
        options = []
        for x0,y0,r0 in seeds:
            variants = []
            for dx in (-2,0,2):
                for dy in (-2,0,2):
                    for r in range(max(lo,r0-3),min(hi,r0+3)+1):
                        x,y = x0+dx,y0+dy
                        if x-r<0 or y-r<0 or x+r>=w or y+r>=h:
                            continue
                        ring,team = self.ring(masks,x,y,r)
                        if ring >= .55:
                            variants.append((ring,x,y,r,team))
            if variants:
                # Keep a few geometrically different radii for identity comparison.
                variants.sort(key=lambda a:(a[0],-abs(a[3]-r0)),reverse=True)
                chosen = []
                for v in variants:
                    if all(abs(v[1]-u[1])+abs(v[2]-u[2])+abs(v[3]-u[3]) >= 3 for u in chosen):
                        chosen.append(v)
                    if len(chosen)==3:
                        break
                options.extend(chosen)
        if not options:
            return []
        crops = [image[y-r:y+r+1,x-r:x+r+1] for _,x,y,r,_ in options]
        matches = self.matcher.match(crops)
        candidates = []
        for (ring,x,y,r,team),(name,score,margin) in zip(options,matches):
            if score < .70 or margin < .12:
                continue
            candidates.append(dict(x=float(x),y=float(y),r=float(r),team=teams[team],
                                   name=name,score=score,margin=margin,quality=score+.08*ring))
        kept = []
        for d in sorted(candidates,key=lambda d:d["quality"],reverse=True):
            if all(math.hypot(d["x"]-q["x"],d["y"]-q["y"]) > .75*(d["r"]+q["r"])
                   for q in kept):
                kept.append(d)
        return kept


@dataclass
class Track:
    x: float
    y: float
    r: float
    team: str
    name: str
    score: float
    margin: float
    patch: object
    last_seen: int
    visible: bool = True
    verified: bool = True
    confirmed_frame: int = -1
    votes: deque = field(default_factory=lambda: deque(maxlen=3))


class FrameTracker:
    def __init__(self, fps, device="auto", review_stride=None):
        self.fps = fps
        self.matcher = HeroMatcher(device)
        self.detector = Detector(self.matcher)
        self.tracks = []
        self.frame = -1
        self.scale = 1.0
        self.max_confirm_age = max(round(fps*1.5), 3*(review_stride or round(fps*.5)))

    @staticmethod
    def patch(gray,x,y,r):
        x,y,r = round(x),round(y),round(r)
        if x-r < 0 or y-r < 0 or x+r >= gray.shape[1] or y+r >= gray.shape[0]:
            return None
        return gray[y-r:y+r+1,x-r:x+r+1].copy()

    def follow(self, gray, image):
        masks = self.detector.masks(image)
        h,w = gray.shape
        for tr in self.tracks:
            if tr.patch is None:
                tr.visible = False
                continue
            r = round(tr.r)
            radius = max(8,round(r*.55))
            x,y = round(tr.x),round(tr.y)
            x1,y1 = max(0,x-r-radius),max(0,y-r-radius)
            x2,y2 = min(w,x+r+radius+1),min(h,y+r+radius+1)
            search = gray[y1:y2,x1:x2]
            ph,pw = tr.patch.shape
            if search.shape[0]<ph or search.shape[1]<pw:
                tr.visible=False
                continue
            response = cv2.matchTemplate(search,tr.patch,cv2.TM_CCOEFF_NORMED)
            _,quality,_,loc = cv2.minMaxLoc(response)
            if not np.isfinite(quality) or quality < .58:
                tr.visible=False
                continue
            nx,ny = x1+loc[0]+pw//2,y1+loc[1]+ph//2
            ring, team = self.detector.ring(masks,nx,ny,r)
            if ring < .38 or ("我方","敌方","自身")[team] != tr.team:
                tr.visible=False
                continue
            tr.x,tr.y,tr.visible = nx,ny,True
            tr.last_seen = self.frame
            if quality > .78:
                patch = self.patch(gray,nx,ny,r)
                if patch is not None:
                    tr.patch=patch

    def refresh(self, image, gray):
        detections = self.detector.detect(image)
        unmatched = set(range(len(self.tracks)))
        for d in sorted(detections,key=lambda a:a["score"],reverse=True):
            eligible = []
            for i in unmatched:
                tr = self.tracks[i]
                distance = math.hypot(d["x"]-tr.x,d["y"]-tr.y)
                if tr.team == d["team"] and distance <= 2.0*max(d["r"],tr.r):
                    eligible.append((int(tr.name != d["name"]),distance,i))
            _,distance,i = min(eligible,default=(1,float("inf"),-1))
            if i >= 0 and distance <= 2.0*max(d["r"],self.tracks[i].r):
                tr=self.tracks[i]
                unmatched.remove(i)
                tr.votes.append(d["name"])
                if d["name"] == tr.name:
                    tr.verified=True
                elif list(tr.votes).count(d["name"]) >= 2:
                    tr.name=d["name"]
                    tr.verified=True
                else:
                    tr.verified=False
                tr.x,tr.y,tr.r=d["x"],d["y"],d["r"]
                tr.score,tr.margin=d["score"],d["margin"]
                tr.visible=True
                tr.last_seen=self.frame
                if tr.verified:
                    tr.confirmed_frame=self.frame
                tr.patch=self.patch(gray,tr.x,tr.y,tr.r)
            else:
                tr=Track(d["x"],d["y"],d["r"],d["team"],d["name"],d["score"],
                         d["margin"],self.patch(gray,d["x"],d["y"],d["r"]),self.frame)
                tr.votes.append(d["name"])
                tr.confirmed_frame=self.frame
                self.tracks.append(tr)
        self.tracks=[tr for tr in self.tracks if self.frame-tr.last_seen <= max(2,round(self.fps*.6))]

    def process(self, crop, detect_now=False):
        self.frame += 1
        h,w=crop.shape[:2]
        self.scale=415.0/max(h,w)
        image=cv2.resize(crop,(max(1,round(w*self.scale)),max(1,round(h*self.scale))),
                         interpolation=cv2.INTER_AREA if self.scale<1 else cv2.INTER_CUBIC)
        gray=cv2.cvtColor(image,cv2.COLOR_BGR2GRAY)
        if self.frame:
            self.follow(gray,image)
        if detect_now or self.frame==0:
            self.refresh(image,gray)
        heroes=[]
        for tr in self.tracks:
            if not tr.visible or not tr.verified or self.frame-tr.confirmed_frame > self.max_confirm_age:
                continue
            x,y,r=tr.x,tr.y,tr.r
            box=[max(0,round((x-r)/self.scale)),max(0,round((y-r)/self.scale)),
                 min(w,round((x+r+1)/self.scale)),min(h,round((y+r+1)/self.scale))]
            heroes.append({"name":tr.name,"team":tr.team,"similarity":round(tr.score,4),
                           "margin":round(tr.margin,4),"box_in_minimap":box,
                           "estimated":tr.confirmed_frame != self.frame})
        return heroes
