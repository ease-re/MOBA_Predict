import argparse
if __package__:
    from .core import Recognizer, read_image, write_result, DEFAULT_ASSETS
else:
    from core import Recognizer, read_image, write_result, DEFAULT_ASSETS


def main():
    p = argparse.ArgumentParser(description="王者荣耀小地图英雄识别")
    p.add_argument("image", help="截图或小地图图片")
    p.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"), help="小地图区域")
    p.add_argument("--assets", default=str(DEFAULT_ASSETS), help="小地图素材目录")
    p.add_argument("--out", default="识别输出")
    p.add_argument("--radius", nargs=2, type=int, metavar=("MIN", "MAX"), help="图标半径像素范围")
    p.add_argument("--min-score", type=float, default=0.70)
    args = p.parse_args()
    image = read_image(args.image)
    offset = (0, 0)
    if args.roi:
        x, y, w, h = args.roi
        if min(x, y) < 0 or min(w, h) <= 0 or x+w > image.shape[1] or y+h > image.shape[0]:
            p.error("ROI 超出图片范围")
        image = image[y:y+h, x:x+w]
        offset = (x, y)
    model = Recognizer(args.assets)
    kwargs = dict(min_score=args.min_score)
    if args.radius:
        kwargs.update(min_radius=args.radius[0], max_radius=args.radius[1])
    found = model.detect(image, **kwargs)
    write_result(image, found, args.out, offset)
    for d in found:
        print(f'{d["team"]} {d["name"]}  相似度 {d["score"]:.3f}  {d["box"]}')
    print(f"识别 {len(found)} 个图标，结果已保存至 {args.out}")


if __name__ == "__main__":
    main()
