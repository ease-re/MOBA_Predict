from __future__ import annotations

import subprocess
import ctypes
from ctypes import wintypes
from pathlib import Path

from .config import project_root


SCRCPY_WINDOW_TITLE = "MOBA-VISION-PHONE"


def find_scrcpy_window_handle(process_id: int | None = None) -> int | None:
    """Return the titled scrcpy window, optionally restricted to its process."""
    try:
        import pygetwindow as gw

        user32 = ctypes.WinDLL("user32", use_last_error=True)
        get_window_pid = user32.GetWindowThreadProcessId
        get_window_pid.argtypes = (ctypes.c_void_p, ctypes.POINTER(ctypes.c_ulong))
        get_window_pid.restype = ctypes.c_ulong
        for window in gw.getWindowsWithTitle(SCRCPY_WINDOW_TITLE):
            hwnd = int(getattr(window, "_hWnd", 0) or 0)
            if not hwnd:
                continue
            if process_id is not None:
                owner_pid = ctypes.c_ulong()
                get_window_pid(ctypes.c_void_p(hwnd), ctypes.byref(owner_pid))
                if int(owner_pid.value) != int(process_id):
                    continue
            return hwnd
    except Exception:
        pass
    return None


def stop_scrcpy_process(process: subprocess.Popen | None) -> None:
    """Stop one scrcpy instance completely before another connection starts."""
    if process is None or process.poll() is not None:
        return
    try:
        process.terminate()
    except OSError:
        return
    try:
        process.wait(timeout=2.0)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
        except OSError:
            return
        try:
            process.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            pass


def get_client_size(hwnd: int) -> tuple[int, int]:
    """Read the host panel's real Win32 client size (avoids Qt/DPI rounding)."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    rect = wintypes.RECT()
    get_client_rect = user32.GetClientRect
    get_client_rect.argtypes = (ctypes.c_void_p, ctypes.POINTER(wintypes.RECT))
    get_client_rect.restype = ctypes.c_int
    if not get_client_rect(ctypes.c_void_p(int(hwnd)), ctypes.byref(rect)):
        error = ctypes.get_last_error()
        raise OSError(error, "Unable to read phone panel client size")
    return max(1, rect.right - rect.left), max(1, rect.bottom - rect.top)


def embed_scrcpy_window(hwnd: int, parent_hwnd: int, width: int, height: int) -> None:
    """Turn scrcpy's top-level window into a borderless child of the phone panel."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    get_window_long = user32.GetWindowLongPtrW
    get_window_long.argtypes = (ctypes.c_void_p, ctypes.c_int)
    get_window_long.restype = ctypes.c_ssize_t
    set_window_long = user32.SetWindowLongPtrW
    set_window_long.argtypes = (ctypes.c_void_p, ctypes.c_int, ctypes.c_ssize_t)
    set_window_long.restype = ctypes.c_ssize_t
    set_parent = user32.SetParent
    set_parent.argtypes = (ctypes.c_void_p, ctypes.c_void_p)
    set_parent.restype = ctypes.c_void_p

    hwnd_ptr = ctypes.c_void_p(int(hwnd))
    parent_ptr = ctypes.c_void_p(int(parent_hwnd))
    g_wl_style = -16
    ws_popup = 0x80000000
    ws_caption = 0x00C00000
    ws_thickframe = 0x00040000
    ws_sysmenu = 0x00080000
    ws_minimizebox = 0x00020000
    ws_maximizebox = 0x00010000
    ws_child = 0x40000000
    ws_visible = 0x10000000
    style = get_window_long(hwnd_ptr, g_wl_style)
    style &= ~(ws_popup | ws_caption | ws_thickframe | ws_sysmenu | ws_minimizebox | ws_maximizebox)
    style |= ws_child | ws_visible
    set_window_long(hwnd_ptr, g_wl_style, style)
    ctypes.set_last_error(0)
    set_parent(hwnd_ptr, parent_ptr)
    error = ctypes.get_last_error()
    if error:
        raise OSError(error, "SetParent failed while embedding scrcpy")
    resize_embedded_scrcpy_window(hwnd, width, height)


def resize_embedded_scrcpy_window(hwnd: int, width: int, height: int) -> None:
    user32 = ctypes.WinDLL("user32", use_last_error=True)
    set_window_pos = user32.SetWindowPos
    set_window_pos.argtypes = (
        ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_int, ctypes.c_uint,
    )
    set_window_pos.restype = ctypes.c_int
    flags = 0x0004 | 0x0020 | 0x0040 | 0x0100  # NOZORDER, NOACTIVATE, FRAMECHANGED, SHOWWINDOW
    if not set_window_pos(ctypes.c_void_p(int(hwnd)), None, 0, 0, max(1, int(width)), max(1, int(height)), flags):
        error = ctypes.get_last_error()
        if error:
            raise OSError(error, "Unable to resize embedded scrcpy window")


def close_legacy_scrcpy_window() -> None:
    """Close the floating project mirror left by earlier app versions."""
    try:
        import pygetwindow as gw

        for window in gw.getWindowsWithTitle(SCRCPY_WINDOW_TITLE):
            try:
                window.close()
            except Exception:
                continue
    except Exception:
        pass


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


def find_connected_device() -> tuple[Path | None, str | None, str]:
    """Return the bundled ADB path and first authorized device serial."""
    adb = find_adb()
    if adb is None:
        return None, None, "未找到内置 adb.exe，请检查 vendor 目录。"
    try:
        result = subprocess.run(
            [str(adb), "devices"],
            cwd=str(adb.parent),
            capture_output=True,
            text=True,
            timeout=12,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        output = (result.stdout or result.stderr or "").strip()
    except Exception as exc:
        return adb, None, f"ADB 检测失败: {exc}"
    devices: list[str] = []
    for line in output.splitlines()[1:]:
        fields = line.split()
        if len(fields) >= 2 and fields[1] == "device":
            devices.append(fields[0])
    if not devices:
        return adb, None, "未检测到已授权的 Android 设备。请开启 USB 调试，并在手机上允许此电脑调试。\n\n" + output
    return adb, devices[0], f"已连接手机 {devices[0]}，画面将固定显示在程序窗口内。"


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
        return process, "scrcpy 投屏已启动，窗口画面正在接入识别。"
    except Exception as exc:
        return None, f"启动投屏失败: {exc}"
