#!/usr/bin/env python3
"""Screenshot ONE X11 window (run inside WSL) by a part of its title, e.g. the Gazebo or the PID tuner window:
    python3 grab_window.py "PID Tuner" out.png [--size 1600x900]

Windows-side capture of WSLg windows returns black and so does a Qt/root-window grab under Xwayland, but
XGetImage on the window itself returns its pixels. Only that window is read: nothing else on the screen.
--size resizes the window first (then waits 2 s for it to redraw).
"""
import argparse
import ctypes
import ctypes.util
import os
import time

X = ctypes.cdll.LoadLibrary(ctypes.util.find_library("X11"))
X.XOpenDisplay.restype = ctypes.c_void_p
X.XDefaultRootWindow.restype = ctypes.c_ulong
X.XDefaultRootWindow.argtypes = [ctypes.c_void_p]
X.XQueryTree.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong), ctypes.POINTER(ctypes.c_ulong),
                         ctypes.POINTER(ctypes.POINTER(ctypes.c_ulong)), ctypes.POINTER(ctypes.c_uint)]
X.XFetchName.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_char_p)]
X.XGetGeometry.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.POINTER(ctypes.c_ulong)] + \
    [ctypes.POINTER(ctypes.c_int)] * 2 + [ctypes.POINTER(ctypes.c_uint)] * 4
X.XResizeWindow.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_uint, ctypes.c_uint]
X.XGetImage.restype = ctypes.c_void_p
X.XGetImage.argtypes = [ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_int, ctypes.c_uint, ctypes.c_uint,
                        ctypes.c_ulong, ctypes.c_int]


class XImage(ctypes.Structure):
    _fields_ = [("width", ctypes.c_int), ("height", ctypes.c_int), ("xoffset", ctypes.c_int), ("format", ctypes.c_int),
                ("data", ctypes.POINTER(ctypes.c_ubyte)), ("byte_order", ctypes.c_int), ("bitmap_unit", ctypes.c_int),
                ("bitmap_bit_order", ctypes.c_int), ("bitmap_pad", ctypes.c_int), ("depth", ctypes.c_int),
                ("bytes_per_line", ctypes.c_int), ("bits_per_pixel", ctypes.c_int)]


def find_window(d, part):
    def walk(w):
        name = ctypes.c_char_p()
        if X.XFetchName(d, w, ctypes.byref(name)) and name.value and part.encode() in name.value:
            return w
        root, parent, kids, n = ctypes.c_ulong(), ctypes.c_ulong(), ctypes.POINTER(ctypes.c_ulong)(), ctypes.c_uint()
        if X.XQueryTree(d, w, ctypes.byref(root), ctypes.byref(parent), ctypes.byref(kids), ctypes.byref(n)):
            for i in range(n.value):
                hit = walk(kids[i])
                if hit:
                    return hit
        return None
    return walk(X.XDefaultRootWindow(d))


def size_of(d, w):
    root, x, y = ctypes.c_ulong(), ctypes.c_int(), ctypes.c_int()
    wd, ht, bw, dp = ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint(), ctypes.c_uint()
    X.XGetGeometry(d, w, ctypes.byref(root), ctypes.byref(x), ctypes.byref(y),
                   ctypes.byref(wd), ctypes.byref(ht), ctypes.byref(bw), ctypes.byref(dp))
    return wd.value, ht.value


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("title")
    ap.add_argument("out")
    ap.add_argument("--size", help="resize the window first, e.g. 1600x900")
    a = ap.parse_args()
    d = X.XOpenDisplay(os.environ.get("DISPLAY", ":0").encode())
    if not d:
        raise SystemExit("no X display")
    w = find_window(d, a.title)
    if not w:
        raise SystemExit(f"no X11 window with '{a.title}' in its title")
    if a.size:
        X.XResizeWindow(d, w, *map(int, a.size.split("x")))
        X.XSync(d, 0)
        time.sleep(2.0)
    wd, ht = size_of(d, w)
    img = X.XGetImage(d, w, 0, 0, wd, ht, 0xFFFFFFFF, 2)          # 2 = ZPixmap
    if not img:
        raise SystemExit("XGetImage failed")
    xi = ctypes.cast(img, ctypes.POINTER(XImage)).contents
    if xi.bits_per_pixel != 32:
        raise SystemExit(f"unsupported {xi.bits_per_pixel} bpp")
    raw = ctypes.string_at(xi.data, xi.bytes_per_line * xi.height)
    from PyQt5.QtGui import QImage                                  # only to write the PNG
    if not QImage(raw, xi.width, xi.height, xi.bytes_per_line, QImage.Format_RGB32).save(a.out):
        raise SystemExit("could not write " + a.out)
    print(f"window 0x{w:x} {xi.width}x{xi.height} -> {a.out}")


if __name__ == "__main__":
    main()
