# 英雄识别人工校正数据由主界面“标注英雄样本”生成：
# datasets/moba_players_v2/images/{train,val,test}
# datasets/moba_players_v2/labels/{train,val,test}
# YOLO 类别：0=enemy，1=ally，2=self。
#
# 数据划分必须按对局划分，不能把同一局的相邻帧随机到 train/test。
# 标准输入为 362x355 小地图；推荐先收集多局样本再训练，不以增强同一张图代替新场景。
