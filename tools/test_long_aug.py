"""
Visualize what model actually sees: longest UniMER samples with full augmentation pipeline.

Берёт топ-N самых длинных формул из data_cache/unimer/manifest.json,
прогоняет каждую через preprocess + apply_augmentations несколько раз с
разной случайностью, и собирает HTML-страницу для визуальной проверки.

Цель — убедиться что:
 1. длинные формулы не теряют края (нет клипа от affine/rotation)
 2. клетка/elastic/dilate/blur не съедают мелкие детали
 3. бюджет 128×2800 утилизирован

Usage:
    python tools/test_long_aug.py
    python tools/test_long_aug.py --top 20 --variants 4
    python tools/test_long_aug.py --dataset unimer --stage 1
"""

import argparse
import html
import json
import os
import sys
import shutil
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import load_config              # noqa: E402
from data.preprocess import (                # noqa: E402
    crop_to_content, resize_preserve_aspect, apply_augmentations,
)


def _load_image_from_npy(path: str) -> np.ndarray:
    return np.load(path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="rtx4060_8gb",
                   choices=["rtx4060_8gb", "rtx5090_32gb"])
    p.add_argument("--dataset", default="unimer",
                   help="имя датасета (default: unimer)")
    p.add_argument("--stage", type=int, default=1, choices=[1, 2, 3],
                   help="стадия для elastic params (default: 1)")
    p.add_argument("--top", type=int, default=15,
                   help="сколько самых длинных формул проверить (default: 15)")
    p.add_argument("--variants", type=int, default=3,
                   help="сколько раз прогнать каждую формулу через aug (default: 3)")
    p.add_argument("--output-dir", default="test_long_aug")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--sort-by", default="length", choices=["length", "width"],
                   help="сортировать по длине формулы (default) или ширине картинки")
    args = p.parse_args()

    import random
    random.seed(args.seed)
    np.random.seed(args.seed)

    config = load_config(args.profile)

    manifest_path = Path(f"data_cache/{args.dataset}/manifest.json")
    if not manifest_path.exists():
        print(f"Нет {manifest_path}. Сначала сделай prepare_data.py --datasets {args.dataset}")
        sys.exit(1)

    with manifest_path.open(encoding="utf-8") as f:
        manifest = json.load(f)

    # train split — на нём как раз и применяются аугментации
    train = [m for m in manifest if m.get("split", "train") == "train"]
    if not train:
        train = manifest
    train.sort(key=lambda m: m.get(args.sort_by, 0), reverse=True)
    top = train[:args.top]

    print(f"Profile: {args.profile}  dataset: {args.dataset}  stage: {args.stage}")
    print(f"Top {args.top} by {args.sort_by}:")
    for m in top[:5]:
        print(f"  length={m.get('length'):4d} width={m.get('width'):5d}  "
              f"{m.get('formula','')[:80]}")
    print(f"  ... ({args.top - 5} more)" if args.top > 5 else "")

    # ── augmentation params (как в реальном тренировочном loop) ──
    if args.stage == 1:
        elastic_p, e_alpha, e_sigma = 0.2, 8, 4
    elif args.stage == 2:
        elastic_p, e_alpha, e_sigma = 0.5, 20, 5
    else:
        elastic_p, e_alpha, e_sigma = 0.3, 10, 5

    elastic_factor = {
        "im2latex":    config.elastic_factor_im2latex,
        "synthetic":   config.elastic_factor_synthetic,
        "handwritten": config.elastic_factor_handwritten,
        "unimer":      config.elastic_factor_unimer,
    }.get(args.dataset, 1.0)
    grid_factor = {
        "im2latex":    config.grid_aug_factor_im2latex,
        "synthetic":   config.grid_aug_factor_synthetic,
        "handwritten": config.grid_aug_factor_handwritten,
        "unimer":      config.grid_aug_factor_unimer,
    }.get(args.dataset, 1.0)

    aug_kwargs = {
        "dilate_erode_prob":    config.aug_dilate_erode_prob,
        "noise_prob":           config.aug_noise_prob,
        "noise_sigma":          config.aug_noise_sigma,
        "blur_prob":            config.aug_blur_prob,
        "brightness_prob":      config.aug_brightness_prob,
        "brightness_limit":     config.aug_brightness_limit,
        "contrast_limit":       config.aug_contrast_limit,
        "affine_prob":          config.aug_affine_prob,
        "affine_rotate_deg":    config.aug_affine_rotate_deg,
        "affine_shear_deg":     config.aug_affine_shear_deg,
        "affine_scale_range":   config.aug_affine_scale_range,
        "grid_cell_range":      (config.grid_cell_min, config.grid_cell_max),
        "grid_intensity_range": (config.grid_intensity_min, config.grid_intensity_max),
        "grid_jitter":          config.grid_line_jitter,
        "grid_line_noise":      config.grid_line_noise,
    }
    strength = config.augment_strength_max
    grid_p = config.grid_aug_prob * grid_factor

    print(f"\nAugmentation params:")
    print(f"  strength: {strength}    grid_p (effective): {grid_p}")
    print(f"  elastic: p={elastic_p}, alpha={e_alpha}, sigma={e_sigma}, factor={elastic_factor}")
    print(f"  affine_rotate_deg: {config.aug_affine_rotate_deg}    "
          f"affine_scale_range: {config.aug_affine_scale_range}")

    out_root = Path(args.output_dir)
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)

    rows: list[dict] = []
    total = args.top * (args.variants + 1)   # +1 for baseline (no aug)
    pbar = tqdm(total=total, unit="img")

    for idx, m in enumerate(top):
        raw_path = m["npy_path"]
        if not Path(raw_path).is_absolute() and not Path(raw_path).exists():
            raw_path = str(Path("data_cache") / args.dataset / Path(raw_path).name)
        try:
            raw = _load_image_from_npy(raw_path)
        except FileNotFoundError:
            print(f"Не найден npy: {raw_path}, пропуск")
            pbar.update(args.variants + 1)
            continue

        # baseline: crop + resize, без augmentation
        baseline = resize_preserve_aspect(crop_to_content(raw), config.target_height, config.max_width)
        baseline_fname = f"{idx:02d}_baseline.png"
        PILImage.fromarray(baseline).save(out_root / baseline_fname)
        pbar.update(1)

        variants = []
        for v in range(args.variants):
            cropped = crop_to_content(raw)
            resized = resize_preserve_aspect(cropped, config.target_height, config.max_width)
            aug = apply_augmentations(
                resized,
                dataset_type=args.dataset,
                elastic_p=elastic_p,
                elastic_alpha=e_alpha,
                elastic_sigma=e_sigma,
                strength=strength,
                elastic_factor=elastic_factor,
                grid_aug_prob=grid_p,
                **aug_kwargs,
            )
            v_fname = f"{idx:02d}_aug{v}.png"
            PILImage.fromarray(aug).save(out_root / v_fname)
            variants.append(v_fname)
            pbar.update(1)

        rows.append({
            "idx":      idx,
            "length":   m.get("length"),
            "width":    m.get("width"),
            "formula":  m.get("formula", ""),
            "baseline": baseline_fname,
            "variants": variants,
        })

    pbar.close()
    _write_html(out_root, rows, args, config, strength, grid_p, elastic_p, elastic_factor)
    print(f"\nГотово. Открой: {(out_root / 'index.html').resolve()}")


def _write_html(out_root: Path, rows: list[dict], args, config,
                strength: float, grid_p: float, elastic_p: float,
                elastic_factor: float) -> None:
    parts: list[str] = []
    parts.append("<!DOCTYPE html><html><head><meta charset='utf-8'>")
    parts.append("<title>Longest UniMER + augmentation check</title>")
    parts.append("<style>")
    parts.append("""
    body { font-family: -apple-system, sans-serif; background: #fafafa;
           color: #222; margin: 1.5em; }
    h1 { font-size: 1.4em; }
    h2 { font-size: 1.1em; border-bottom: 1px solid #ddd; padding-bottom: 4px;
         margin-top: 2em; color: #444; }
    .params { background: #fff; padding: 10px; border: 1px solid #ddd;
              font-family: monospace; font-size: 0.85em; margin-bottom: 1em; }
    .formula { font-family: 'Consolas', monospace; background: #fff;
               border: 1px solid #ddd; padding: 6px; margin: 6px 0;
               font-size: 0.8em; white-space: pre-wrap; word-break: break-word; }
    .label { font-family: monospace; font-size: 0.8em;
             color: #555; padding: 2px 0; }
    .label.base { color: #060; font-weight: 600; }
    .row img { max-width: 1400px; max-height: 180px; background: #fff;
               border: 1px solid #ccc; display: block; margin: 4px 0; }
    .meta { font-size: 0.85em; color: #888; }
    """)
    parts.append("</style></head><body>")
    parts.append(f"<h1>Longest {args.dataset} ({args.sort_by}) + aug pipeline (stage {args.stage})</h1>")
    parts.append("<div class='params'>")
    parts.append(f"strength: {strength} &nbsp; grid_p (effective): {grid_p:.2f} &nbsp; "
                 f"elastic: p={elastic_p} factor={elastic_factor:.2f}<br>")
    parts.append(f"affine_rotate_deg: {config.aug_affine_rotate_deg} &nbsp; "
                 f"affine_shear_deg: {config.aug_affine_shear_deg} &nbsp; "
                 f"affine_scale_range: {config.aug_affine_scale_range} &nbsp; "
                 f"affine_prob: {config.aug_affine_prob}<br>")
    parts.append(f"dilate_erode_prob: {config.aug_dilate_erode_prob} &nbsp; "
                 f"noise_prob: {config.aug_noise_prob} &nbsp; "
                 f"blur_prob: {config.aug_blur_prob} &nbsp; "
                 f"brightness_prob: {config.aug_brightness_prob}")
    parts.append("</div>")

    for r in rows:
        parts.append(f"<h2>#{r['idx']:02d} &nbsp; "
                     f"<span class='meta'>length={r['length']}  width={r['width']}</span></h2>")
        parts.append(f"<div class='formula'>{html.escape(r['formula'])}</div>")
        parts.append("<div class='row'>")
        parts.append(f"<div class='label base'>baseline (crop + resize, no aug)</div>")
        parts.append(f"<img src='{html.escape(r['baseline'])}' loading='lazy'>")
        for i, v in enumerate(r["variants"]):
            parts.append(f"<div class='label'>aug variant #{i}</div>")
            parts.append(f"<img src='{html.escape(v)}' loading='lazy'>")
        parts.append("</div>")

    parts.append("</body></html>")
    (out_root / "index.html").write_text("".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
