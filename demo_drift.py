"""Synthetic demonstration. Compare both methods against the included sprite."""
from pathlib import Path
import numpy as np
from PIL import Image
from pixelgrid import recover
from test_pixelgrid import warp

if __name__ == "__main__":
    base = Path(__file__).resolve().parent / "examples"
    target = np.array(Image.open(base / "MonaLisa-80.png").convert("RGB"))
    distorted = warp(target, amplitude=.6, pitch=12)
    distorted.save(base / "warped.png")
    crop = (27, 11, 47, 31)
    source_box = tuple(v * 12 for v in crop)
    preview = Image.new("RGB", (1472, 480), "#f6f4ef")
    preview.paste(distorted.crop(source_box).resize((480, 480), 0))
    for i, mode in enumerate(("uniform", "auto"), start=1):
        rgba, info = recover(distorted, mode=mode)
        colors = rgba[..., :3]
        if colors.shape != target.shape:
            raise ValueError(f"Grid size mismatch: {info['grid']}")
        error = np.count_nonzero(np.any(colors != target, axis=-1))
        print(f"{info['mode']} | {error} changed cells out of {target.shape[0]*target.shape[1]}")
        Image.fromarray(colors).save(base / (info["mode"] + ".png"))
        face = Image.fromarray(colors).crop(crop)
        preview.paste(face.resize((480, 480), 0), (i*496, 0))
    preview.save(base / "Drift-Test.png", optimize=True)
