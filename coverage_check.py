"""Аудит покрытия символов и токенов в synthetic-датасете.

Проверяет, что каждая русская/латинская буква, цифра, типичная пунктуация
и базовые LaTeX-команды встречаются в сгенерированных подписях
(`data_synthetic/labels.json`) хотя бы N раз. Это нужно потому что
synthetic — единственный источник кириллицы для модели до stage 3,
и если какой-то буквы там нет — embedding останется неактивированным,
а handwritten OCR на конспектах с этой буквой выдаст UNK.

Два режима:
    # Анализ непосредственно по шаблонам (без рендера), быстро. Полезно
    # ДО запуска генерации чтобы увидеть gap'ы и доправить шаблоны:
    python coverage_check.py --source templates

    # Анализ по сгенерированному labels.json (точная статистика по факту):
    python coverage_check.py --source generated

    # Custom labels path:
    python coverage_check.py --labels data_synthetic/labels.json

Дефолт: generated если есть labels.json, иначе templates.

Exit code: 0 если все цели покрыты, 1 если хоть один gap найден.
Покрытие выводится таблицей с подсветкой проблем.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter

from data.tokenizer import LaTeXTokenizer


# Целевое покрытие — минимальное число вхождений каждого элемента.
TARGETS = {
    "cyr_lower":     50,   # абвгдеёжзийклмнопрстуфхцчшщъыьэюя (33)
    "cyr_upper":     30,   # АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ (33)
    "lat_lower":     30,   # a-z (26)
    "lat_upper":     30,   # A-Z (26)
    "digits":       100,   # 0-9 (10)
    "punct":         20,
    "latex_cmds":    10,
}

CYR_LOWER = "абвгдеёжзийклмнопрстуфхцчшщъыьэюя"
CYR_UPPER = "АБВГДЕЁЖЗИЙКЛМНОПРСТУФХЦЧШЩЪЫЬЭЮЯ"
LAT_LOWER = "abcdefghijklmnopqrstuvwxyz"
LAT_UPPER = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DIGITS    = "0123456789"
# Часто встречающаяся пунктуация в конспектах (без $: он не "пунктуация"
# в нашем смысле, а делимитер math-режима — статистика по нему отдельно).
PUNCT     = ". , ; : ? ! ( ) [ ] { } - / + * = < > ' \"".split()

# Базовые LaTeX-команды, без которых модель не сможет генерировать математику.
LATEX_CMDS = [
    r"\frac", r"\int", r"\sum", r"\lim", r"\sqrt", r"\binom",
    r"\sin", r"\cos", r"\tan", r"\log", r"\ln", r"\exp",
    r"\alpha", r"\beta", r"\gamma", r"\delta", r"\epsilon", r"\varepsilon",
    r"\theta", r"\lambda", r"\mu", r"\pi", r"\sigma", r"\tau", r"\varphi",
    r"\partial", r"\nabla", r"\infty", r"\to", r"\cdot", r"\times",
    r"\leq", r"\geq", r"\neq", r"\approx", r"\equiv", r"\pm",
    r"\mathbb", r"\mathrm", r"\mathbf", r"\mathcal",
    r"\begin", r"\end",
]


def _load_source_lines(args: argparse.Namespace) -> tuple[list[str], str]:
    """Возвращает (lines, source_description). Lines — список текстов которые
    анализируем (либо шаблоны, либо сгенерированные подписи)."""
    src = args.source
    if src == "auto":
        src = "generated" if os.path.exists(args.labels) else "templates"

    if src == "templates":
        # Импортируем TEMPLATES напрямую — никакой генерации не нужно.
        from generate_synthetic import TEMPLATES
        return [t for t, _ in TEMPLATES], f"templates ({len(TEMPLATES)} шт.)"

    if src == "generated":
        if not os.path.exists(args.labels):
            print(f"ERROR: {args.labels} не существует. "
                  f"Запусти 'python generate_synthetic.py' или используй --source templates.",
                  file=sys.stderr)
            sys.exit(2)
        with open(args.labels, encoding="utf-8") as f:
            labels = json.load(f)
        lines = list(labels.values()) if isinstance(labels, dict) else list(labels)
        return lines, f"generated labels ({len(lines)} шт., {args.labels})"

    raise ValueError(f"unknown --source {src!r}")


def _count_chars(lines: list[str]) -> Counter:
    """Per-character counts по всем строкам."""
    c = Counter()
    for line in lines:
        c.update(line)
    return c


def _count_tokens(lines: list[str]) -> Counter:
    """Per-token counts (включая LaTeX команды) после LaTeXTokenizer.tokenize."""
    c = Counter()
    for line in lines:
        c.update(LaTeXTokenizer.tokenize(line))
    return c


def _check_group(label: str, items: list[str], freq: Counter,
                 target: int) -> tuple[int, list[tuple[str, int]]]:
    """Возвращает (n_ok, list_of_(item, count) для проблемных)."""
    problems: list[tuple[str, int]] = []
    n_ok = 0
    for item in items:
        n = freq.get(item, 0)
        if n < target:
            problems.append((item, n))
        else:
            n_ok += 1
    return n_ok, problems


def _print_group(label: str, total: int, n_ok: int,
                 problems: list[tuple[str, int]], target: int) -> None:
    status = "OK" if not problems else f"GAP ({len(problems)} < {target})"
    print(f"  {label:14} {n_ok:3}/{total:3}  [{status}]")
    if problems:
        # Подсветим самые редкие (часто это и есть полностью отсутствующие = 0).
        problems.sort(key=lambda x: x[1])
        head = problems[:12]
        rest = len(problems) - len(head)
        items_str = "  ".join(f"{repr(it)}={n}" for it, n in head)
        suffix = f"  +{rest} more" if rest > 0 else ""
        print(f"    под порогом: {items_str}{suffix}")


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["templates", "generated", "auto"],
                   default="auto",
                   help="templates: анализ исходных шаблонов (без рендера). "
                        "generated: анализ сгенерированного labels.json. "
                        "auto (default): generated если есть, иначе templates.")
    p.add_argument("--labels", default="data_synthetic/labels.json",
                   help="Путь к labels.json (для --source generated).")
    p.add_argument("--scale", type=float, default=1.0,
                   help="Масштаб таргетов. Например 0.1 при анализе 5k smoke-генерации "
                        "ослабляет таргеты в 10× (50 → 5).")
    args = p.parse_args()

    lines, src_desc = _load_source_lines(args)
    print(f"\nИсточник: {src_desc}")

    char_freq = _count_chars(lines)
    tok_freq  = _count_tokens(lines)

    # Для шаблонов (без рендера) семантика "цели" другая: каждая буква должна
    # ПРИСУТСТВОВАТЬ хотя бы в одном шаблоне (≥1). Числовые таргеты применяются
    # к сгенерированным labels (там есть мультипликация через placeholders +
    # повтор шаблонов в 500k). Для override используй --scale.
    is_templates = "templates" in src_desc
    scale = args.scale if args.scale != 1.0 else (1.0 if not is_templates else 0.0)
    print(f"Режим целей: {'≥1 (presence)' if scale == 0.0 else f'numeric × {scale:g}'}\n")

    def _t(name: str) -> int:
        return 1 if scale == 0.0 else max(1, int(TARGETS[name] * scale))

    groups = [
        ("cyr_lower",   list(CYR_LOWER),  char_freq, _t("cyr_lower")),
        ("cyr_upper",   list(CYR_UPPER),  char_freq, _t("cyr_upper")),
        ("lat_lower",   list(LAT_LOWER),  char_freq, _t("lat_lower")),
        ("lat_upper",   list(LAT_UPPER),  char_freq, _t("lat_upper")),
        ("digits",      list(DIGITS),     char_freq, _t("digits")),
        ("punct",       PUNCT,            char_freq, _t("punct")),
        ("latex_cmds",  LATEX_CMDS,       tok_freq,  _t("latex_cmds")),
    ]

    print("Coverage report:")
    total_problems = 0
    for label, items, freq, target in groups:
        n_ok, problems = _check_group(label, items, freq, max(1, target))
        _print_group(label, len(items), n_ok, problems, max(1, target))
        total_problems += len(problems)

    # Доп. инфа: 8 самых редких per-character и per-token (отфильтрованные на
    # буквенно-цифровые, чтобы не загромождать редкими символами вроде ↔).
    print("\nДополнительно — 12 самых редких токенов (всех типов):")
    rare_toks = sorted(tok_freq.items(), key=lambda x: x[1])[:12]
    for t, n in rare_toks:
        print(f"    {n:>6}  {t!r}")

    if total_problems == 0:
        print("\nВсё покрыто — таргеты достигнуты по всем группам.")
        return 0
    print(f"\nНайдено {total_problems} элементов под порогом. "
          f"Добавь шаблоны с этими символами/командами и повтори.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
