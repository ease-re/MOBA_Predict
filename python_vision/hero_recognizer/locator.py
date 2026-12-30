from pathlib import Path
from functools import lru_cache
import cv2
import numpy as np
if __package__:
    from .core import DEFAULT_ASSETS, read_image
else:
    from core import DEFAULT_ASSETS, read_image


@lru_cache(maxsize=4)
def _reference(path):
    ref = read_image(path, cv2.IMREAD_GRAYSCALE)
    sift = cv2.SIFT_create(nfeatures=2500)
    points, descriptors = sift.detectAndCompute(ref, None)
    return ref.shape, points, descriptors


def locate_minimap(image, assets=DEFAULT_ASSETS):
    """Return an (x, y, width, height) box, or None when matching is weak."""
    path = str(Path(assets) / "background" / "base1.jpg")
    try:
        (rh, rw), kp, desc = _reference(path)
    except (ValueError, OSError):
        return None
    height, width = image.shape[:2]
    scale = min(1.0, 2400.0 / max(height, width))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    if scale < 1:
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    sift = cv2.SIFT_create(nfeatures=3500)
    points, target = sift.detectAndCompute(gray, None)
    if desc is None or target is None or len(target) < 2:
        return None
    pairs = cv2.BFMatcher().knnMatch(desc, target, k=2)
    good = [a for pair in pairs if len(pair) == 2 for a, b in [pair] if a.distance < .75*b.distance]
    if len(good) < 8:
        return None
    src = np.float32([kp[m.queryIdx].pt for m in good])
    dst = np.float32([points[m.trainIdx].pt for m in good])
    matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                              ransacReprojThreshold=4)
    if matrix is None or mask is None:
        return None
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < 8 or inliers.mean() < .30:
        return None
    if cv2.contourArea(cv2.convexHull(src[inliers])) < .02*rw*rh:
        return None
    ref = read_image(path, cv2.IMREAD_GRAYSCALE)
    aligned = cv2.warpAffine(gray, matrix, (rw, rh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    a = cv2.GaussianBlur(ref, (0,0), 3).astype(np.float32)
    b = cv2.GaussianBlur(aligned, (0,0), 3).astype(np.float32)
    if min(float(a.std()), float(b.std())) < 1 or np.corrcoef(a.ravel(), b.ravel())[0,1] < .43:
        return None
    angle = abs(np.arctan2(matrix[1,0], matrix[0,0]))
    if angle > .12:
        return None
    corners = cv2.transform(np.float32([[[0,0],[rw,0],[rw,rh],[0,rh]]]), matrix)[0] / scale
    x1, y1 = corners.min(axis=0)
    x2, y2 = corners.max(axis=0)
    if x1 < -.06*(x2-x1) or y1 < -.06*(y2-y1) or x2 > width+.06*(x2-x1) or y2 > height+.06*(y2-y1):
        return None
    # Snap to a strong rectangular boundary when the displayed map has a frame.
    fullgray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    gx = np.abs(np.diff(fullgray, axis=1))
    gy = np.abs(np.diff(fullgray, axis=0))
    def snap(pos, limit, profile, span):
        if pos < .025*span:
            return 0
        if limit-pos < .025*span:
            return limit
        radius = max(2, round(.045*span))
        center = int(round(pos))
        lo, hi = max(0, center-radius), min(len(profile), center+radius+1)
        if hi <= lo:
            return center
        best = lo + int(np.argmax(profile[lo:hi]))
        old = min(max(center, 0), len(profile)-1)
        return best+1 if profile[best] > max(12, 1.35*profile[old]) else center
    xa, xb = max(0, int(x1)), min(width, int(x2))
    ya, yb = max(0, int(y1)), min(height, int(y2))
    if xb-xa < 24 or yb-ya < 24:
        return None
    dx, dy = int((xb-xa)*.12), int((yb-ya)*.12)
    xp = gx[ya+dy:yb-dy].mean(axis=0)
    yp = gy[:, xa+dx:xb-dx].mean(axis=1)
    x1 = snap(x1, width, xp, xb-xa)
    x2 = snap(x2, width, xp, xb-xa)
    y1 = snap(y1, height, yp, yb-ya)
    y2 = snap(y2, height, yp, yb-ya)
    x1, x2 = max(0, int(x1)), min(width, int(x2))
    y1, y2 = max(0, int(y1)), min(height, int(y2))
    if x2-x1 < 24 or y2-y1 < 24:
        return None
    return (x1, y1, x2-x1, y2-y1)
