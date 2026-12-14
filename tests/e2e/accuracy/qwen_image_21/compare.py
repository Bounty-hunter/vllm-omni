# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Score six Turbo renders against Diffusers or check exact pixels against a baseline."""

import argparse
import hashlib
import math
from pathlib import Path

from contract import cases, write_json
from PIL import Image


def manifest(folder: Path) -> list[dict]:
    rows = cases()
    expected = [f"req_{i:04d}_0.png" for i in range(len(rows))]
    if sorted(p.name for p in folder.glob("req_*")) != expected:
        raise ValueError(f"Expected exactly six ordered PNGs in {folder}")
    result = []
    for filename, row in zip(expected, rows, strict=True):
        with Image.open(folder / filename) as image:
            if image.size != (1024, 1024) or image.mode != "RGBA" or image.format != "PNG":
                raise ValueError(f"{filename}: {image.size}, {image.mode}, {image.format}")
            result.append(
                dict(
                    file=filename,
                    seed=row["seed"],
                    size=list(image.size),
                    mode=image.mode,
                    rgba_sha256=hashlib.sha256(image.tobytes()).hexdigest(),
                )
            )
    return result


def scores(prediction: Image.Image, reference: Image.Image) -> dict:
    # Same metrics and RGBA normalization as main's Qwen-Image-2.1 accuracy test.
    import numpy as np

    from tests.e2e.accuracy.helpers import compute_image_ssim_psnr

    ssim, psnr = compute_image_ssim_psnr(prediction=prediction, reference=reference, compare_mode="RGBA")
    alpha = np.abs(np.asarray(prediction, dtype=np.float32)[..., 3] - np.asarray(reference, dtype=np.float32)[..., 3])
    if not math.isfinite(ssim) or math.isnan(psnr):
        raise ValueError("Non-finite image similarity")
    return {"ssim": ssim, "psnr_db": "inf" if psnr == math.inf else psnr, "alpha_mae": float((alpha / 255).mean())}


def compare(reference: Path, prediction: Path, *, similarity: bool = False) -> dict:
    manifest(reference)
    rows = manifest(prediction)
    for row in rows:
        with Image.open(reference / row["file"]) as ref, Image.open(prediction / row["file"]) as pred:
            row["bitwise"] = pred.size == ref.size and pred.mode == ref.mode and pred.tobytes() == ref.tobytes()
            if similarity:
                row.update(scores(pred, ref))
    return {"bitwise": all(r["bitwise"] for r in rows), "images": rows}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("prediction", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--similarity", action="store_true", help="Report reference scores without a bitwise gate")
    args = parser.parse_args()
    report = compare(args.reference, args.prediction, similarity=args.similarity)
    write_json(args.report, report)
    print(report)
    if not args.similarity and not report["bitwise"]:
        raise SystemExit(1)
