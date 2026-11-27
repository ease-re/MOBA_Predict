# 将小地图 ROI 截图放在以下目录：
# datasets/moba/images/train, images/val, images/test
# 标注文件使用 YOLO txt 格式，类别 0=enemy，1=ally。
#
# 数据划分必须按对局划分，不能把同一局的相邻帧随机到 train/test。
# 推荐至少 20 场不同对局；小目标标注时保持小地图原生分辨率，避免先放大再标注。
