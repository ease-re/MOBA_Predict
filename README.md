# MOBA Predict

王者荣耀小地图视觉识别研究项目，包含桌面工作室和两个历史 Python 识别版本。识别效果受分辨率、遮挡、图标版本和视频压缩影响，实际准确率需用标注视频评估。

## 项目结构

| 目录 | 内容 |
|---|---|
| [MOBA-MapStudio](MOBA-MapStudio/README.md) | 原有桌面工作室，支持小地图定位、坐标显示和地图重绘，另有标注与训练工具。 |
| [python_vision](python_vision/README.md) | 独立的图片识别 V1 与视频识别 V3，含共享代码和运行素材。 |
| `MOBA-MapStudio-Windows-Portable.zip` | 原有 Windows 便携包。 |

## 快速启动 Python 识别版

建议 Windows 使用 Python 3.11 或更新版本。在仓库根目录执行

```powershell
cd python_vision
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe hero_recognizer_v1/app.py
```

视频版使用

```powershell
.\.venv\Scripts\python.exe hero_video_studio_v3/app.py
```

V3 支持导入视频、固定小地图范围、逐帧跟踪、定期身份复核和边播边识别。默认复核间隔为 0.5 秒。CUDA 版 PyTorch 为可选依赖，安装方式见 [Python 识别说明](python_vision/README.md)。

## 运行桌面工作室

参阅 [MOBA-MapStudio 使用说明](MOBA-MapStudio/README.md)。Windows 下可进入该目录运行 `run.bat`。

## 素材与许可

游戏画面及英雄图标的权利属于其各自权利人。Python 版本使用本地 `wzry_map_dataset-main` 中提供的素材；该副本未附明确的再分发许可证，公开复用或再次分发前请核对上游许可及游戏素材授权。原有工作室的第三方说明见 [THIRD_PARTY_NOTICES](MOBA-MapStudio/THIRD_PARTY_NOTICES.md)。

## 下载 Python 版本

[MOBA-Python-Vision.zip](packages/MOBA-Python-Vision.zip) 包含图片 V1、视频 V3 和运行素材。解压后参阅包内 README。
