from __future__ import annotations

import subprocess
from pathlib import Path

from .config import project_root


SCRCPY_WINDOW_TITLE = "MOBA-VISION-PHONE"


def find_scrcpy() -> Path | None:
    root = project_root()
    candidates = sorted(root.glob("vendor/**/scrcpy.exe"))
    if candidates:
        return candidates[0]
    return None


def find_adb(scrcpy_path: Path | None = None) -> Path | None:
    if scrcpy_path:
        adb = scrcpy_path.parent / "adb.exe"
        if adb.exists():
            return adb
    root = project_root()
    candidates = sorted(root.glob("vendor/**/adb.exe"))
    return candidates[0] if candidates else None


def adb_devices(scrcpy_path: Path | None = None) -> str:
    adb = find_adb(scrcpy_path)
    if adb is None:
        return "未找到 adb.exe"
    try:
        result = subprocess.run(
            [str(adb), "devices"],
            cwd=str(adb.parent),
            capture_output=True,
            text=True,
            timeout=12,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        return (result.stdout or result.stderr or "").strip()
    except Exception as exc:
        return f"adb 检测失败: {exc}"


def launch_scrcpy() -> tuple[subprocess.Popen | None, str]:
    scrcpy = find_scrcpy()
    if scrcpy is None:
        return None, "未找到内置 scrcpy，请检查 vendor 目录。"
    devices = adb_devices(scrcpy)
    lines = [line.strip() for line in devices.splitlines() if line.strip()]
    attached = [line for line in lines[1:] if "\tdevice" in line]
    if not attached:
        return (
            None,
            "未检测到 Android 设备。请连接手机，开启开发者选项与 USB 调试，并在手机上允许调试。\n\n"
            + devices,
        )
    command = [
        str(scrcpy),
        f"--window-title={SCRCPY_WINDOW_TITLE}",
        "--max-size=1280",
        "--video-bit-rate=8M",
        "--no-audio",
        "--stay-awake",
    ]
    try:
        process = subprocess.Popen(
            command,
            cwd=str(scrcpy.parent),
            creationflags=getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0),
        )
        return process, "投屏已启动。窗口出现后点击“开始分析”。"
    except Exception as exc:
        return None, f"启动投屏失败: {exc}"
