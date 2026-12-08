"""把录制到的 raw_XXXXXX.bin（BGR 320x240）批量转成 JPG/PNG。"""
import argparse
import pathlib

import cv2
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("src", help="frames 目录（含 raw_*.bin）")
ap.add_argument("--dst", default="")
ap.add_argument("--fmt", default="jpg", choices=["jpg", "png"])
ap.add_argument("--w", type=int, default=320)
ap.add_argument("--h", type=int, default=240)
a = ap.parse_args()

src = pathlib.Path(a.src)
dst = pathlib.Path(a.dst) if a.dst else src / f"converted_{a.fmt}"
dst.mkdir(parents=True, exist_ok=True)
n = 0
for f in sorted(src.glob("raw_*.bin")):
    buf = np.fromfile(f, np.uint8)
    if buf.size != a.w * a.h * 3:
        print("跳过尺寸不符:", f.name, buf.size)
        continue
    img = buf.reshape(a.h, a.w, 3)
    out = dst / (f.stem + "." + a.fmt)
    if a.fmt == "png":
        cv2.imwrite(str(out), img)
    else:
        cv2.imwrite(str(out), img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    n += 1
print(f"转换 {n} 张 -> {dst}")
