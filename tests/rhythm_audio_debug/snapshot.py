"""Capture the debug UI's own window as a BGR image (Windows only; for ``--snapshot``)."""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

import numpy as np

_PW_RENDERFULLCONTENT = 2
_SRCCOPY = 0x00CC0020


class _BitmapInfoHeader(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


def grab_window(frame_id: str) -> np.ndarray | None:
    """Render the toplevel whose ``wm_frame()`` id is given; None when not possible."""
    if sys.platform != "win32":
        return None
    vp = ctypes.c_void_p
    user32 = ctypes.WinDLL("user32")
    gdi32 = ctypes.WinDLL("gdi32")
    user32.GetWindowRect.argtypes = [vp, ctypes.POINTER(wintypes.RECT)]
    user32.GetWindowDC.argtypes = [vp]
    user32.GetWindowDC.restype = vp
    user32.ReleaseDC.argtypes = [vp, vp]
    user32.PrintWindow.argtypes = [vp, vp, ctypes.c_uint]
    gdi32.CreateCompatibleDC.argtypes = [vp]
    gdi32.CreateCompatibleDC.restype = vp
    gdi32.CreateCompatibleBitmap.argtypes = [vp, ctypes.c_int, ctypes.c_int]
    gdi32.CreateCompatibleBitmap.restype = vp
    gdi32.SelectObject.argtypes = [vp, vp]
    gdi32.SelectObject.restype = vp
    gdi32.BitBlt.argtypes = [vp, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
                             vp, ctypes.c_int, ctypes.c_int, wintypes.DWORD]
    gdi32.GetDIBits.argtypes = [vp, vp, ctypes.c_uint, ctypes.c_uint, vp, vp, ctypes.c_uint]
    gdi32.DeleteObject.argtypes = [vp]
    gdi32.DeleteDC.argtypes = [vp]

    hwnd = vp(int(frame_id, 16))
    rect = wintypes.RECT()
    if not user32.GetWindowRect(hwnd, ctypes.byref(rect)):
        return None
    w, h = rect.right - rect.left, rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None
    hdc_win = user32.GetWindowDC(hwnd)
    hdc = gdi32.CreateCompatibleDC(hdc_win)
    bmp = gdi32.CreateCompatibleBitmap(hdc_win, w, h)
    old = gdi32.SelectObject(hdc, bmp)
    try:
        if not user32.PrintWindow(hwnd, hdc, _PW_RENDERFULLCONTENT):
            gdi32.BitBlt(hdc, 0, 0, w, h, hdc_win, 0, 0, _SRCCOPY)
        info = _BitmapInfoHeader()
        info.biSize = ctypes.sizeof(info)
        info.biWidth = w
        info.biHeight = -h  # top-down rows
        info.biPlanes = 1
        info.biBitCount = 32
        buf = ctypes.create_string_buffer(w * h * 4)
        if not gdi32.GetDIBits(hdc, bmp, 0, h, buf, ctypes.byref(info), 0):
            return None
    finally:
        gdi32.SelectObject(hdc, old)
        gdi32.DeleteObject(bmp)
        gdi32.DeleteDC(hdc)
        user32.ReleaseDC(hwnd, hdc_win)
    return np.frombuffer(buf.raw, dtype=np.uint8).reshape(h, w, 4)[:, :, :3].copy()
