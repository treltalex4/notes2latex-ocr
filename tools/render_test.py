"""
Render a visual test sheet: templates × fonts.

Для каждой из 8 категорий шаблонов берётся несколько образцов, и каждый рендерится
со всеми обнаруженными шрифтами (printed + handwritten). Результат:

    test_renders/
        index.html              ← открыть в браузере для удобного просмотра
        <category>/
            <idx>_<font>.png

Usage:
    python tools/render_test.py                       # 2 шаблона из каждой категории
    python tools/render_test.py --per-category 1      # быстрый прогон (1 × 8 = 8 шаблонов)
    python tools/render_test.py --per-category 3 --fonts handwritten   # только рукописные
    python tools/render_test.py --output-dir my_test
"""

import argparse
import html
import os
import random
import shutil
import sys
from pathlib import Path

# allow `python tools/render_test.py` from repo root
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image as PILImage   # noqa: E402

from config import load_config       # noqa: E402
from generate_synthetic import (     # noqa: E402
    _BY_CATEGORY,
    _PRINTED_FONTS_PDFLATEX,
    _PRINTED_FONTS_XELATEX,
    _discover_handwritten_fonts,
    _fill,
    _render,
    _check_xelatex,
    _check_pdflatex,
)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--profile", default="rtx4060_8gb",
                   choices=["rtx4060_8gb", "rtx5090_32gb"])
    p.add_argument("--per-category", type=int, default=2,
                   help="сколько шаблонов брать из каждой категории (default: 2)")
    p.add_argument("--fonts", default="all",
                   choices=["all", "handwritten", "printed"],
                   help="какие шрифты использовать")
    p.add_argument("--output-dir", default="test_renders",
                   help="директория результата")
    p.add_argument("--seed", type=int, default=42,
                   help="seed для выбора шаблонов и LetterSpace/rotation")
    p.add_argument("--font-size", type=int, default=None,
                   help="фиксированный размер шрифта (по умолчанию 14)")
    p.add_argument("--dpi", type=int, default=150,
                   help="DPI рендера (default 150)")
    args = p.parse_args()

    config = load_config(args.profile)
    random.seed(args.seed)

    engine = "xelatex" if config.synthetic_use_xelatex else "pdflatex"
    check = _check_xelatex if config.synthetic_use_xelatex else _check_pdflatex
    if not check():
        print(f"{engine} не найден. Установите TeX Live или MiKTeX.")
        sys.exit(1)

    # ── fonts ──
    printed_candidates = (_PRINTED_FONTS_XELATEX if config.synthetic_use_xelatex
                          else _PRINTED_FONTS_PDFLATEX)

    fonts: list[tuple[str, object]] = []
    if args.fonts in ("all", "printed"):
        for name, arg in printed_candidates:
            fonts.append((name, arg))
    if args.fonts in ("all", "handwritten") and config.synthetic_use_xelatex:
        for fe in _discover_handwritten_fonts(config.synthetic_handwritten_dir):
            fonts.append((fe["name"], fe))

    if not fonts:
        print("Нет шрифтов для рендера.")
        sys.exit(1)

    print(f"Engine: {engine}    fonts: {len(fonts)}    "
          f"per-category: {args.per_category}    seed: {args.seed}")

    # ── output dir ──
    out_root = Path(args.output_dir)
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True)

    # ── pick templates ──
    samples_by_cat: dict[str, list[tuple[int, str]]] = {}
    for cat, pool in _BY_CATEGORY.items():
        if not pool:
            continue
        picks = random.sample(pool, min(args.per_category, len(pool)))
        # _fill подставит случайные имена переменных, чтобы было реалистично
        samples_by_cat[cat] = [(i, _fill(t)) for i, (t, _) in enumerate(picks)]

    total_renders = sum(len(s) for s in samples_by_cat.values()) * len(fonts)
    print(f"Total renders: {total_renders} (est. {total_renders * 2}s for xelatex)")

    # ── render loop ──
    rows: list[dict] = []   # for HTML
    font_size = args.font_size if args.font_size is not None else 14

    from tqdm import tqdm
    pbar = tqdm(total=total_renders, unit="img")

    for cat, samples in samples_by_cat.items():
        cat_dir = out_root / cat
        cat_dir.mkdir(exist_ok=True)
        for idx, content in samples:
            row = {"category": cat, "idx": idx, "content": content, "renders": []}
            for font_name, font_desc in fonts:
                img = _render(content, font_desc, font_size, config, dpi=args.dpi)
                pbar.update(1)
                if img is None:
                    row["renders"].append((font_name, None))
                    continue
                fname = f"{idx:02d}_{font_name}.png"
                fpath = cat_dir / fname
                PILImage.fromarray(img).save(fpath)
                row["renders"].append((font_name, f"{cat}/{fname}"))
            rows.append(row)
    pbar.close()

    # ── index.html ──
    _write_html(out_root, rows, fonts, engine)
    print(f"\nГотово. Открой: {(out_root / 'index.html').resolve()}")


def _write_html(out_root: Path, rows: list[dict],
                fonts: list[tuple[str, object]], engine: str) -> None:
    parts: list[str] = []
    parts.append("<!DOCTYPE html><html><head><meta charset='utf-8'>")
    parts.append("<title>notes2latex synthetic render test</title>")
    parts.append("<style>")
    parts.append("""
    body { font-family: -apple-system, sans-serif; background: #fafafa;
           color: #222; margin: 1.5em; }
    h1 { font-size: 1.4em; }
    h2 { font-size: 1.15em; border-bottom: 1px solid #ddd; padding-bottom: 4px;
         margin-top: 2em; color: #444; }
    .content { font-family: 'Consolas', monospace; background: #fff;
               border: 1px solid #ddd; padding: 8px; margin: 8px 0;
               font-size: 0.85em; white-space: pre-wrap; word-break: break-word; }
    .render-row { display: flex; align-items: center;
                  margin: 4px 0; padding: 4px;
                  border-bottom: 1px dotted #eee; }
    .font-label { width: 280px; font-family: monospace; font-size: 0.85em;
                  color: #555; padding-right: 12px; }
    .font-label.hw { color: #06c; font-weight: 600; }
    .render-row img { max-width: 1100px; max-height: 150px;
                      background: #fff; border: 1px solid #ccc; }
    .fail { color: #c33; font-style: italic; }
    """)
    parts.append("</style></head><body>")
    parts.append(f"<h1>Synthetic render test — engine: {engine}</h1>")

    # navigation
    cats_seen = []
    for r in rows:
        if r["category"] not in cats_seen:
            cats_seen.append(r["category"])
    parts.append("<p>")
    for cat in cats_seen:
        parts.append(f"<a href='#{cat}'>{cat}</a> &nbsp; ")
    parts.append("</p>")

    cur_cat = None
    cur_idx = None
    for r in rows:
        if r["category"] != cur_cat:
            cur_cat = r["category"]
            parts.append(f"<h2 id='{cur_cat}'>{html.escape(cur_cat)}</h2>")
            cur_idx = None
        if r["idx"] != cur_idx:
            cur_idx = r["idx"]
            parts.append(f"<div class='content'>{html.escape(r['content'])}</div>")
        for font_name, rel in r["renders"]:
            css_class = "hw" if font_name.startswith("hw_") else ""
            parts.append("<div class='render-row'>")
            parts.append(f"<span class='font-label {css_class}'>{html.escape(font_name)}</span>")
            if rel is None:
                parts.append("<span class='fail'>render FAILED</span>")
            else:
                parts.append(f"<img src='{html.escape(rel)}' loading='lazy'>")
            parts.append("</div>")

    parts.append("</body></html>")
    (out_root / "index.html").write_text("".join(parts), encoding="utf-8")


if __name__ == "__main__":
    main()
