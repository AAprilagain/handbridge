"""Pack the downloaded stock videos as silent 24-frame RGBA sheets.

Run once with the directory of source MP4 files. No network or per-user data
is accessed. See handbridge/assets/vfx/README.md for the source and terms.
"""

import argparse
from pathlib import Path

import cv2
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "handbridge" / "assets" / "vfx"
# Clip, inclusive frame range, crop on a 480x270 reference frame, output tile.
CLIPS = {
    "chidori": ("chidoriOrganic", 18, 41, (50, 0, 430, 270), (400, 284)),
    "clone": ("kage2", 2, 65, (168, 14, 312, 264), (186, 320)),
    "summon": ("kage", 6, 57, (178, 0, 302, 248), (160, 320)),
    "fireball": ("fireball", 4, 34, (105, 0, 375, 270), (320, 320)),
    "jet": ("flamethrower", 138, 177, (58, 4, 480, 200), (416, 192)),
    "wall": ("bonfire", 23, 46, (157, 0, 322, 170), (180, 188)),
    "sparks": ("sparks", 145, 186, (110, 36, 350, 216), (240, 180)),
    "rush": ("linesHorizontal", 0, 23, (0, 0, 480, 270), (352, 176)),
}


def composite(name, frame):
    """Key the black matte and store unassociated color for Qt's alpha renderer."""
    bgr = frame.astype(np.float32) / 255
    value = bgr.max(axis=2)
    if name == "rush":
        alpha = np.clip((.76-value)*2, 0, 1)
        rgb = np.full_like(bgr, (.98, .76, .68))
    elif name in ("clone", "summon"):
        # The two smoke renders have very different white points.
        intensity = np.clip((value-.018) * (2.42 if name == "clone" else 1.08), 0, 1)
        alpha = np.clip(intensity*1.58, 0, 1)
        rgb = (.39+.61*intensity[:, :, None]) * np.array([1., .99, .98], np.float32)
    else:
        gain = {"wall": 2.4, "jet": 1.5, "sparks": 5., "fireball": 1.28, "chidori": 1.55}[name]
        bgr = np.clip((bgr-.023)*gain, 0, 1)
        if name == "chidori":
            bgr *= (1., .96, .84)
        elif name != "sparks":
            bgr *= (.60, .88, 1.)
        alpha = bgr.max(axis=2)
        rgb = bgr / np.maximum(.01, alpha[:, :, None])
    if name == "jet":
        alpha, rgb = alpha[:, ::-1], rgb[:, ::-1]
    # Attenuate edges before scaling, including the flame's cropped base.
    y, x = np.indices(alpha.shape, dtype=np.float32)
    h, w = alpha.shape
    feather = np.minimum(np.minimum(x, w-1-x), np.minimum(y, h-1-y))
    if name == "rush":
        feather = np.minimum(feather, np.minimum(x, w-1-x)*.15)
    alpha *= np.clip(feather / (22 if name in ("wall", "jet") else 8), 0, 1)
    rgb[alpha < .003] = 0
    return np.rint(np.dstack((rgb, alpha))*255).astype(np.uint8)


def pack(source, name, clip):
    movie, first, last, rect, (tw, th) = clip
    path = source / (movie + ".mp4")
    cap = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 2])
    if not cap.isOpened():
        raise ValueError(f"Cannot open {path}")
    try:
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        x0, y0, x1, y1 = (round(z*r) for z, r in zip(rect, (width/480, height/270)*2))
        sample = {round(t): i for i, t in enumerate(np.linspace(first, last, 24))}
        sheet = np.zeros((4*th, 6*tw, 4), np.uint8)
        for n in range(last+1):
            if not cap.grab():
                raise ValueError(f"Incomplete clip {path} at frame {n}")
            if n not in sample:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise ValueError(f"Cannot decode frame {n} of {path}")
            tile = cv2.resize(frame[y0:y1, x0:x1], (tw, th), interpolation=cv2.INTER_AREA)
            row, col = divmod(sample[n], 6)
            sheet[row*th:(row+1)*th, col*tw:(col+1)*tw] = composite(name, tile)
    finally:
        cap.release()
    ok, data = cv2.imencode(".webp", sheet, [cv2.IMWRITE_WEBP_QUALITY, 89])
    if not ok:
        raise ValueError(f"Could not encode {name}")
    (OUT / (name + ".webp")).write_bytes(data.tobytes())
    print(name, len(data), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    for name, clip in CLIPS.items():
        pack(args.source, name, clip)
