from bisect import bisect_left
from math import hypot


def boxes_at(rows, frame, max_gap, frames=None):
    """Return observed boxes or conservative interpolations between matching heroes."""
    if not rows:
        return []
    if frames is None:
        frames = [r["frame"] for r in rows]
    i = bisect_left(frames, frame)
    def observed(row):
        return [dict(h, estimated=h.get("estimated", False)) for h in row["heroes"]]
    if i < len(rows) and frames[i] == frame:
        return observed(rows[i])
    if i == len(rows):
        if frame-frames[-1] <= max_gap*2/3:
            return [dict(h, estimated=True) for h in rows[-1]["heroes"]]
        return []
    if i == 0:
        return []
    left, right = rows[i-1], rows[i]
    gap = right["frame"] - left["frame"]
    if gap <= 0 or gap > max_gap:
        return []
    t = (frame-left["frame"]) / gap
    remaining = list(right["heroes"])
    result = []
    for a in left["heroes"]:
        choices = []
        ax1, ay1, ax2, ay2 = a["box_in_minimap"]
        for j, b in enumerate(remaining):
            if (a["name"], a["team"]) != (b["name"], b["team"]):
                continue
            bx1, by1, bx2, by2 = b["box_in_minimap"]
            distance = hypot((ax1+ax2-bx1-bx2)/2, (ay1+ay2-by1-by2)/2)
            choices.append((distance, j))
        if not choices:
            continue
        distance, j = min(choices)
        # Avoid linking distant detections or likely identity switches.
        size = max(ax2-ax1, ay2-ay1, 1)
        if distance > 4*size:
            continue
        b = remaining.pop(j)
        box = [round(x+(y-x)*t) for x, y in zip(a["box_in_minimap"], b["box_in_minimap"])]
        result.append(dict(a, box_in_minimap=box, estimated=True))
    return result
