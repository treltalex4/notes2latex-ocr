"""
Probe handwritten fonts: check Cyrillic coverage, OpenType features, recommend include/skip.

Usage:
    python tools/probe_fonts.py
    python tools/probe_fonts.py --dir fonts/handwritten
    python tools/probe_fonts.py --json fonts/probe_report.json
"""

import argparse
import json
import os
import sys
from pathlib import Path

try:
    from fontTools.ttLib import TTFont, TTLibError
except ImportError:
    print("fontTools не установлен. Установите: pip install fonttools")
    sys.exit(1)


CYR_LOWER = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
CYR_UPPER = CYR_LOWER.upper()
LAT_LOWER = "abcdefghijklmnopqrstuvwxyz"
LAT_UPPER = LAT_LOWER.upper()
DIGITS = "0123456789"
PUNCT = ".,;:!?()[]{}<>+-*/=\"'"

REQUIRED_CYR = "абвгдежзиклмноЁйЪЫЬЯ"  # дешёвый smoke-test: если этих нет — шрифт не подходит


def _coverage(cmap: dict, chars: str) -> tuple[int, str]:
    missing = [c for c in chars if ord(c) not in cmap]
    return len(chars) - len(missing), "".join(missing)


def _features(font: TTFont) -> list[str]:
    feats = set()
    for table_tag in ("GSUB", "GPOS"):
        if table_tag not in font:
            continue
        table = font[table_tag].table
        if table is None or table.FeatureList is None:
            continue
        for fr in table.FeatureList.FeatureRecord:
            feats.add(fr.FeatureTag)
    return sorted(feats)


def probe_font(path: Path) -> dict:
    info: dict = {"path": str(path), "name": path.name, "ok": False}
    try:
        font = TTFont(str(path), lazy=True)
    except TTLibError as e:
        info["error"] = f"TTLibError: {e}"
        return info
    except Exception as e:
        info["error"] = f"{type(e).__name__}: {e}"
        return info

    try:
        cmap = font.getBestCmap()
    except Exception as e:
        info["error"] = f"no cmap: {e}"
        return info

    cyr_low_ok,  cyr_low_miss  = _coverage(cmap, CYR_LOWER)
    cyr_up_ok,   cyr_up_miss   = _coverage(cmap, CYR_UPPER)
    lat_low_ok,  _             = _coverage(cmap, LAT_LOWER)
    lat_up_ok,   _             = _coverage(cmap, LAT_UPPER)
    dig_ok,      _             = _coverage(cmap, DIGITS)
    punct_ok,    _             = _coverage(cmap, PUNCT)
    req_ok,      req_miss      = _coverage(cmap, REQUIRED_CYR)

    info.update({
        "cyr_lower":   f"{cyr_low_ok}/{len(CYR_LOWER)}",
        "cyr_upper":   f"{cyr_up_ok}/{len(CYR_UPPER)}",
        "cyr_missing_lower": cyr_low_miss,
        "cyr_missing_upper": cyr_up_miss,
        "lat_lower":   f"{lat_low_ok}/{len(LAT_LOWER)}",
        "lat_upper":   f"{lat_up_ok}/{len(LAT_UPPER)}",
        "digits":      f"{dig_ok}/{len(DIGITS)}",
        "punct":       f"{punct_ok}/{len(PUNCT)}",
        "features":    _features(font),
        "ok":          req_ok == len(REQUIRED_CYR),
    })

    feats = info["features"]
    info["has_calt"] = "calt" in feats
    info["stylistic_sets"] = [f for f in feats if f.startswith("ss")]
    info["has_dlig"] = "dlig" in feats   # discretionary ligatures
    info["has_liga"] = "liga" in feats

    # ─── recommendation ───
    if not info["ok"]:
        info["recommendation"] = "SKIP"
        info["reason"] = f"missing required Cyrillic: {req_miss!r}"
    elif cyr_low_ok < len(CYR_LOWER) or cyr_up_ok < len(CYR_UPPER):
        info["recommendation"] = "PARTIAL"
        info["reason"] = (
            f"partial Cyrillic: lower={cyr_low_ok}/{len(CYR_LOWER)} "
            f"upper={cyr_up_ok}/{len(CYR_UPPER)}; "
            f"missing_lower={cyr_low_miss!r} missing_upper={cyr_up_miss!r}"
        )
    else:
        info["recommendation"] = "INCLUDE"
        info["reason"] = "full Cyrillic coverage"

    return info


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dir", default="fonts/handwritten",
                   help="directory with .ttf/.otf files (default: fonts/handwritten)")
    p.add_argument("--json", default=None,
                   help="optional path to write JSON report")
    args = p.parse_args()

    root = Path(args.dir)
    if not root.is_dir():
        print(f"Directory not found: {root}")
        sys.exit(1)

    files = sorted([p for p in root.iterdir() if p.suffix.lower() in (".ttf", ".otf")])
    if not files:
        print(f"No .ttf/.otf in {root}")
        sys.exit(1)

    print(f"Probing {len(files)} fonts in {root}\n")

    reports = []
    n_include, n_partial, n_skip = 0, 0, 0
    for f in files:
        info = probe_font(f)
        reports.append(info)
        rec = info.get("recommendation", "ERROR")
        if rec == "INCLUDE":   n_include += 1
        elif rec == "PARTIAL": n_partial += 1
        else:                  n_skip += 1

        marker = {"INCLUDE": "[+]", "PARTIAL": "[~]", "SKIP": "[-]"}.get(rec, "[!]")
        print(f"{marker} {f.name}")
        if "error" in info:
            print(f"      ERROR: {info['error']}")
            continue
        print(f"      cyr {info['cyr_lower']} low / {info['cyr_upper']} up   "
              f"lat {info['lat_lower']}/{info['lat_upper']}  "
              f"dig {info['digits']}  punct {info['punct']}")
        if info.get("stylistic_sets") or info.get("has_calt"):
            extras = []
            if info["has_calt"]:        extras.append("calt")
            if info["has_dlig"]:        extras.append("dlig")
            if info["stylistic_sets"]:  extras.append(",".join(info["stylistic_sets"]))
            print(f"      OT-features: {' '.join(extras)}")
        print(f"      -> {rec}: {info['reason']}")
        print()

    print(f"\nSummary: include={n_include}  partial={n_partial}  skip={n_skip}")

    include_list = [r["name"] for r in reports if r.get("recommendation") in ("INCLUDE", "PARTIAL")]
    print(f"\nUsable for synthetic ({len(include_list)} fonts):")
    for name in include_list:
        print(f"  {name}")

    if args.json:
        out = Path(args.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            json.dump(reports, fh, ensure_ascii=False, indent=2)
        print(f"\nJSON report -> {out}")


if __name__ == "__main__":
    main()
