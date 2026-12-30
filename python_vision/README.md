# Python 识别版本

## 目录

- `hero_recognizer_v1` 图片版，手动框选小地图后识别英雄。
- `hero_video_studio_v3` 视频版，自动定位或手动框选，逐帧跟踪、每 0.5 秒复核身份，支持边播边识别和 JSON/CSV 导出。
- `hero_recognizer` 两个版本所需的共享识别与定位代码。
- `wzry_map_dataset-main` 运行所需的底图和三组英雄图标。

## 安装和启动

在本目录执行

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe hero_recognizer_v1/app.py
```

启动视频版

```powershell
.\.venv\Scripts\python.exe hero_video_studio_v3/app.py
```

计算设备默认为自动，未安装 CUDA 时使用 CPU。若需要 CUDA，请根据 [PyTorch 官方安装页](https://pytorch.org/get-started/locally/) 为同一虚拟环境安装兼容的 CUDA 版 PyTorch。视频版界面可选择计算设备。CUDA 只加速身份向量匹配，定位和跟踪仍在 CPU；是否提速需实测。

## 视频使用

1. 导入本地视频，确认自动定位的小地图范围。定位失败时手动框选。
2. 点击“边播边识别”，或点击“开始识别”离线处理。
3. 实线框为复核结果，虚线框为跟踪估计。可停止后导出结果。

实时模式只使用当前帧和历史跟踪状态。处理速度不足时会累积延迟，保留所有帧。视频播放无音频。分数是相似度，不能视为准确率。

## 测试

```powershell
.\.venv\Scripts\python.exe hero_video_studio_v3/test_tracking.py
.\.venv\Scripts\python.exe hero_video_studio_v3/test_live.py
```

测试使用合成图标和模拟读取顺序。真实对局准确率需另外标注评估，可使用 V3 内的 evaluate.py 对人工标注结果评估。V3 目录保留原始版本说明与快照清单，其中旧路径以本页为准。

## 素材说明

底图与图标来自本地提供的 `wzry_map_dataset-main` 副本。该副本未附明确的再分发许可证，素材权利归原权利人。再次分发前请核对上游许可及游戏素材授权。
