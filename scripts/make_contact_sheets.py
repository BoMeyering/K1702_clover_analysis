"""Contact sheets: raw image | ground-truth mask | predicted mask, side by side.

Usage:
    uv run scripts/make_contact_sheets.py \
        --images data/raw/sainfoin_leaves/images \
        --targets data/processed_hq/sainfoin_leaves/targets \
        --preds outputs/sainfoin_e14_labeled/masks \
        --mapping metadata/sainfoin_target_mapping.json \
        --holdout TLI_E+K_923 TLI_SGF0898_002 TLI_SGF1192_003 \
        -o outputs/sainfoin_e14_labeled/contact_sheets

Targets and predictions are class-index PNGs. Writes one sheet per image plus overview.jpg
(holdout images first). Each row is labelled with the stem, split, and per-class IoU.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

PAD = 12
HEADER = 64


def colorize(mask: np.ndarray, colors: np.ndarray) -> np.ndarray:
    return colors[np.clip(mask, 0, len(colors) - 1)]


def iou_per_class(gt: np.ndarray, pred: np.ndarray, n: int) -> list[float | None]:
    out = []
    for c in range(n):
        g, p = gt == c, pred == c
        union = np.logical_or(g, p).sum()
        out.append(None if union == 0 else float(np.logical_and(g, p).sum() / union))
    return out


def resize_h(img: np.ndarray, h: int, nearest: bool = False) -> np.ndarray:
    w = round(img.shape[1] * h / img.shape[0])
    return cv2.resize(
        img, (w, h), interpolation=cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
    )


def put(img, text, org, scale, color=(20, 20, 20), thick=2):
    cv2.putText(
        img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA
    )


def make_row(raw, gt_rgb, pred_rgb, title, subtitle, h):
    panels = [resize_h(raw, h), resize_h(gt_rgb, h, True), resize_h(pred_rgb, h, True)]
    pw = panels[0].shape[1]
    W = 3 * pw + 4 * PAD
    row = np.full((h + HEADER + PAD, W, 3), 255, np.uint8)
    s = h / 1000
    put(row, title, (PAD, int(HEADER * 0.45)), 0.9 * max(s, 0.6))
    put(row, subtitle, (PAD, int(HEADER * 0.9)), 0.6 * max(s, 0.6), (90, 90, 90), 1)
    for i, (p, lab) in enumerate(zip(panels, ["raw", "ground truth", "prediction"])):
        x = PAD + i * (pw + PAD)
        row[HEADER : HEADER + h, x : x + p.shape[1]] = p[:, :pw]
        tw = cv2.getTextSize(lab, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0]
        cv2.rectangle(row, (x, HEADER), (x + tw + 16, HEADER + 28), (255, 255, 255), -1)
        put(row, lab, (x + 8, HEADER + 20), 0.6, thick=1)
    return row


def legend(names, colors, width):
    bar = np.full((48, width, 3), 255, np.uint8)
    x = PAD
    for name, c in zip(names, colors):
        cv2.rectangle(bar, (x, 12), (x + 24, 36), tuple(int(v) for v in c), -1)
        cv2.rectangle(bar, (x, 12), (x + 24, 36), (120, 120, 120), 1)
        put(bar, name, (x + 32, 31), 0.6, thick=1)
        x += 40 + cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)[0][0] + 24
    return bar


def stack(rows, names, colors):
    W = max(r.shape[1] for r in rows)
    rows = [
        np.pad(r, ((0, 0), (0, W - r.shape[1]), (0, 0)), constant_values=255)
        for r in rows
    ]
    return np.vstack([legend(names, colors, W)] + rows)


def main():
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--targets", required=True, type=Path)
    ap.add_argument("--preds", required=True, type=Path)
    ap.add_argument("--mapping", required=True, type=Path)
    ap.add_argument("--holdout", nargs="*", default=[])
    ap.add_argument("-o", "--output-dir", required=True, type=Path)
    ap.add_argument(
        "--sheet-height",
        type=int,
        default=1400,
        help="Panel height in per-image sheets",
    )
    ap.add_argument(
        "--overview-height", type=int, default=600, help="Panel height in overview.jpg"
    )
    args = ap.parse_args()

    mapping = json.loads(args.mapping.read_text())
    items = sorted(mapping.items(), key=lambda kv: kv[1]["class_idx"])
    names = [k for k, _ in items]
    colors = np.array([v["rgb"] for _, v in items], np.uint8)  # RGB

    stems = sorted(p.stem for p in args.targets.glob("*.png"))
    stems.sort(key=lambda s: (s not in args.holdout, s))
    args.output_dir.mkdir(parents=True, exist_ok=True)

    overview, summary = [], []
    for stem in stems:
        pred_path = args.preds / f"{stem}.png"
        if not pred_path.exists():
            print(f"skip {stem}: no prediction")
            continue
        raw = cv2.cvtColor(
            cv2.imread(str(args.images / f"{stem}.jpg")), cv2.COLOR_BGR2RGB
        )
        gt = cv2.imread(str(args.targets / f"{stem}.png"), cv2.IMREAD_UNCHANGED)
        pred = cv2.imread(str(pred_path), cv2.IMREAD_UNCHANGED)
        if gt.shape != raw.shape[:2]:
            gt = cv2.resize(gt, raw.shape[1::-1], interpolation=cv2.INTER_NEAREST)
        if pred.shape != raw.shape[:2]:
            pred = cv2.resize(pred, raw.shape[1::-1], interpolation=cv2.INTER_NEAREST)

        ious = iou_per_class(gt, pred, len(names))
        split = "HOLDOUT" if stem in args.holdout else "train"
        fg = [v for v in ious[1:] if v is not None]
        miou = sum(fg) / len(fg) if fg else float("nan")
        title = f"{stem}  [{split}]"
        sub = (
            "IoU  "
            + "   ".join(
                f"{n}: {'n/a' if v is None else f'{v:.3f}'}"
                for n, v in zip(names, ious)
            )
            + f"   |  fg mIoU: {miou:.3f}"
        )
        summary.append((stem, split, ious, miou))

        gt_rgb, pred_rgb = colorize(gt, colors), colorize(pred, colors)
        sheet = stack(
            [make_row(raw, gt_rgb, pred_rgb, title, sub, args.sheet_height)],
            names,
            colors,
        )
        cv2.imwrite(
            str(args.output_dir / f"{stem}.jpg"),
            cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 92],
        )
        overview.append(
            make_row(raw, gt_rgb, pred_rgb, title, sub, args.overview_height)
        )

    if overview:
        sheet = stack(overview, names, colors)
        cv2.imwrite(
            str(args.output_dir / "overview.jpg"),
            cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR),
            [cv2.IMWRITE_JPEG_QUALITY, 90],
        )

    print(
        f"{'image':<20}{'split':<9}"
        + "".join(f"{n:>11}" for n in names)
        + f"{'fg mIoU':>10}"
    )
    for stem, split, ious, miou in summary:
        print(
            f"{stem:<20}{split:<9}"
            + "".join(f"{'n/a' if v is None else f'{v:.3f}':>11}" for v in ious)
            + f"{miou:>10.3f}"
        )
    print(f"\nwrote {len(overview)} sheets + overview.jpg -> {args.output_dir}")


if __name__ == "__main__":
    main()
