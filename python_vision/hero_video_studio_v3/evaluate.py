import argparse
import json


def iou(a, b):
    overlap = max(0, min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    area_a = max(0,a[2]-a[0])*max(0,a[3]-a[1])
    area_b = max(0,b[2]-b[0])*max(0,b[3]-b[1])
    return overlap/max(1,area_a+area_b-overlap)


def evaluate(prediction, truth, threshold=.3):
    predictions = {int(r["frame"]):r["heroes"] for r in prediction["samples"]}
    tp=fp=fn=spatial=correct=0
    total_iou=0.0
    for row in truth["frames"]:
        gt=row["heroes"]
        pred=predictions.get(int(row["frame"]),[])
        pairs=[]
        for i,a in enumerate(gt):
            for j,b in enumerate(pred):
                score=iou(a["box_in_minimap"],b["box_in_minimap"])
                if score>=threshold:
                    pairs.append((score,i,j))
        used_gt,used_pred=set(),set()
        for score,i,j in sorted(pairs,reverse=True):
            if i in used_gt or j in used_pred:
                continue
            used_gt.add(i); used_pred.add(j)
            spatial+=1
            total_iou+=score
            if (gt[i]["name"],gt[i]["team"]) == (pred[j]["name"],pred[j]["team"]):
                correct+=1; tp+=1
            else:
                fp+=1; fn+=1
        fp+=len(pred)-len(used_pred)
        fn+=len(gt)-len(used_gt)
    return {"true_positive":tp,"false_positive":fp,"false_negative":fn,
            "precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn),
            "identity_accuracy_on_spatial_matches":correct/max(1,spatial),
            "mean_iou_on_spatial_matches":total_iou/max(1,spatial),
            "spatial_matches":spatial,"annotated_frames":len(truth["frames"])}


def main():
    parser=argparse.ArgumentParser(description="评估逐帧英雄识别")
    parser.add_argument("prediction",help="工作室导出的 JSON")
    parser.add_argument("truth",help="人工标注 JSON")
    parser.add_argument("--iou",type=float,default=.3)
    args=parser.parse_args()
    if not 0 < args.iou <= 1:
        parser.error("IoU 阈值必须在 (0,1] 内")
    with open(args.prediction,encoding="utf-8-sig") as f:
        pred=json.load(f)
    with open(args.truth,encoding="utf-8-sig") as f:
        truth=json.load(f)
    print(json.dumps(evaluate(pred,truth,args.iou),ensure_ascii=False,indent=2))


if __name__=="__main__":
    main()
