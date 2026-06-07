from dataclasses import dataclass, field, asdict
from typing import Any


@dataclass
class Config:
    # ===== GPU / Hardware =====
    device: str = "cuda"

    # ===== Model Architecture =====
    d_model: int = 512 # prev - 256
    nhead: int = 16 # prev - 8 (head_dim = d_model/nhead = 32 для обоих профилей)
    num_encoder_layers: int = 8 # prev - 4
    num_decoder_layers: int = 8 # prev - 4
    dim_feedforward: int = 2048 # prev - 1024
    dropout: float = 0.12
    max_seq_len: int = 1024         # верхний предел для PE encoder'а (mem_len = max_width/4)
    use_rope: bool = True           # RoPE в декодере вместо learnable PE

    # ===== CNN Backbone =====
    cnn_channels: tuple = (64, 128, 256, 512) # prev - (32,64,128,256) — удвоено под d_model=512
    target_height: int = 128
    max_width: int = 2800

    # ===== Training =====
    batch_size: int = 8
    val_batch_size: int = 12        # потолок для greedy decode: выше throughput падает


    grad_accum_steps: int = 4       # effective bs = 24 (lr=1e-3 валидирован при bs=32, разница 25% — терпимо)
    grad_clip_norm: float = 0.7 # prev - 0.7; важно для стабильности при сильных augmentations и широких картинках 
    learning_rate: float = 5e-05 # prev 1.2e-4 → катастрофа (val_em 0.55→0.10→0.00). 3e-5 проверенно стабилен (val_em 0.62 на ep1)
    weight_decay: float = 0.00052 # prev - 0.00052
    label_smoothing: float = 0.1    # prev - 0.00117
    epochs_pretrain: int = 10       # prev - 20
    epochs_mixed: int = 20          # этап 2: unimer + synthetic (было 40 — пересмотрено под budget)
    epochs_finetune: int = 20       # этап 3: свой датасет (с replay synthetic)
    warmup_steps: int = 45000    # ~1 эпоха на combined stage 1.
                                 # Steps/epoch = train_batches/grad_accum_steps ≈ 183k/4 ≈ 46k
                                 # (на unimer 956k + synthetic 466k через MultiBucket 50/50).
    patience: int = 2               # early stopping (20% от epochs_pretrain)
    seed: int = 42                  # фиксированный seed (None = random)
    n_em_batches: int = 200           # сколько val-батчей идёт в EM-метрику.
                                     # При val_batch_size=96 это ~1920 примеров,
                                     # достаточно для стабильной оценки EM.
                                     # Если меняешь val_batch_size — пересчитай так,
                                     # чтобы n_em_batches × val_batch_size ≈ 1500-2000.

    

    # ===== Mixed Precision =====
    use_amp: bool = True
    amp_dtype: str = "bfloat16"      # "float16" | "bfloat16"

    # ===== torch.compile =====
    # На Windows держать False — Triton слабо поддерживается.
    # На Linux + современный GPU (Ampere+) даёт 20-40% ускорения,
    # с mode="max-autotune" ещё +5-10% (но компиляция первого шага ~3-5 мин).
    # Чекпоинты сохраняются как "голые" веса (без _orig_mod префикса),
    # поэтому совместимы между compile=True и compile=False.
    use_compile: bool = False
    compile_mode: str = "default"    # "default" | "reduce-overhead" | "max-autotune"

    # ===== Data Loading =====
    # num_workers: ставить ~= числу физических CPU/2 или vCPU/2.
    # 16 vCPU (Linux серверы) → 8. На Windows 6 (меньше из-за spawn overhead).
    num_workers: int = 6
    prefetch_factor: int = 4

    # ===== Datasets =====
    # Stage 1 — основная стадия обучения. Объединили unimer + synthetic в одну
    # стадию (2026-05-31): отдельный pretrain на чистом unimer не нужен, т.к.
    # joint vocab уже фиксирован, оба датасета в одном формате (markdown+LaTeX
    # lite), bucketing держит длинные/короткие в отдельных батчах, augmentation
    # одинакова. Это убирает ~50ч stage 2 train + один tune (~70ч).
    datasets_stage1: list = field(default_factory=lambda: ["unimer", "synthetic"])
    dataset_weights_stage1: dict = field(
        default_factory=lambda: {"unimer": 0.5, "synthetic": 0.5}
    )
    # Stage 2 — опциональный fine-tune. Оставлен для редких случаев (например,
    # дополнительный проход только на synthetic если выявится специфический
    # failure mode). По умолчанию НЕ используется.
    datasets_stage2: list = field(default_factory=lambda: ["unimer", "synthetic"])
    dataset_weights_stage2: dict = field(
        default_factory=lambda: {"unimer": 0.7, "synthetic": 0.3}
    )
    # Стадия 3: handwritten + replay synthetic против catastrophic forgetting
    dataset_weights_stage3: dict = field(
        default_factory=lambda: {"handwritten": 0.82, "synthetic": 0.18}
    )

    # ===== Dataset Quality =====
    synthetic_count: int = 500000           # целевое число изображений
    # Split ratios для synthetic: совпадают с UniMER (validate≈2.95%, test≈1.74%).
    # Назначение split-а делается дет-но в prepare_data.py через hash(fname) — это
    # гарантирует что одни и те же файлы остаются в одном split при append/regen.
    synthetic_val_ratio: float = 0.03       # ~3% → ~15k validate при 500k
    synthetic_test_ratio: float = 0.02      # ~2% → ~10k test при 500k
    latex_templates_count: int = 500        # кол-во уникальных LaTeX-шаблонов
    synthetic_fonts_count: int = 4          # сколько шрифтов выбрать из доступных
    synthetic_font_sizes: list = field(default_factory=lambda: [12, 14, 16])  # printed pt
                                                                              # 10-11pt убраны: при текущем DPI дают <70px высоты,
                                                                              # upscale ~2× в preprocess размывает штрихи

    # 8 категорий шаблонов в generate_synthetic.py (≥200 шт.). Веса задают
    # вероятность выбора категории при генерации. Целевое распределение:
    # ~50% текст-доминирующего, ~30% mixed, ~20% formula-only — близко к
    # реальному распределению в рукописных конспектах.
    synthetic_template_weights: dict = field(
        default_factory=lambda: {
            "text_short":    1.0,
            "text_long":     1.5,
            "mixed_inline":  1.8,
            "mixed_display": 1.0,
            "formula_short": 0.7,
            "formula_long":  0.5,
            "enumeration":   0.6,
            "problem":       1.0,
        }
    )

    synthetic_dpi: int = 280                # DPI рендера. 280 чтобы рендер выходил
                                            # ~120-140 px высотой при 16pt — совпадает с
                                            # target_height=128, минимальный upscale в preprocess.
                                            # На dpi=200 (старое) тонкие шрифты теряли штрихи
                                            # при upscale 1.7-2× через INTER_LINEAR.
    synthetic_min_chars: int = 8            # пропускать контент короче N символов
    synthetic_max_attempts_ratio: int = 6   # max попыток рендера = count × коэффициент

    # ===== Handwritten-style synthetic (xelatex + fontspec) =====
    synthetic_use_xelatex: bool = True              # True: xelatex+fontspec (рукописные TTF/OTF)
                                                    # False: pdflatex (legacy, только printed fonts)
    synthetic_handwritten_dir: str = "fonts/handwritten"
    synthetic_handwritten_ratio: float = 0.6        # доля рендеров с рукописным шрифтом (vs printed)
    synthetic_font_sizes_hw: list = field(default_factory=lambda: [14, 16, 18, 20])  # рукописное крупнее:
                                            # тонкие шрифты (Shlapak, Nicoletta) на 11-12pt дают
                                            # под-пиксельные штрихи которые исчезают после preprocess.
    synthetic_letterspace_range: tuple = (-3.0, 8.0)   # LetterSpace в % от em (per-document random)
    synthetic_rotation_range: tuple = (0.0, 0.0)        # ВЫКЛ — geometric variation идёт через
                                                        # train-time shear, который безопасно работает
                                                        # на любом кадре. Зашивать поворот в картинку
                                                        # = per-image-once вариативность, что хуже
                                                        # чем per-epoch shear.
    synthetic_use_calt: bool = True                  # включать +calt если шрифт поддерживает
    synthetic_use_stylistic_sets: bool = True        # рандомно включать ss01..ss20 если есть
    synthetic_math_as_text: bool = True              # mathastext: буквы/цифры/греческие внутри
                                                     # $...$ рендерятся handwritten шрифтом.
                                                     # \int, \sum, \frac, \sqrt и т.п. остаются
                                                     # Computer Modern. Применяется ТОЛЬКО когда
                                                     # выбран handwritten шрифт.

    # ===== Augmentations =====
    # Per-dataset elastic factor: умножается на elastic_p из расписания.
    # 0.0 = elastic выключен полностью. 1.0 = расписание применяется как есть.
    # im2latex: типографские формулы — нужен мягкий шум. synthetic: рендер
    # LaTeX, должен "притворяться" рукописным — полная сила. handwritten:
    # рукопись уже elastic от природы, дополнительный шум вреден.
    elastic_factor_im2latex: float = 0.4
    elastic_factor_synthetic: float = 1.0
    elastic_factor_handwritten: float = 0.0
    # unimer: печатные формулы как im2latex → мягкий elastic (0.4), НЕ 1.0.
    # Типографский рендер не должен сильно искажаться elastic'ом.
    elastic_factor_unimer: float = 0.4
    augment_strength_max: float = 0.6       # верхний потолок не-elastic curriculum

    # Grid augmentation: имитация тетрадной клетки на чистых im2latex/synthetic.
    # Подготавливает модель к stage 3 (handwritten почти всегда на клетке).
    # handwritten уже имеет грид от природы — factor=0.
    grid_aug_prob: float = 0.8              # базовая вероятность наложения сетки
    grid_aug_factor_im2latex: float = 1.0
    grid_aug_factor_synthetic: float = 1.0
    grid_aug_factor_handwritten: float = 0.0
    grid_aug_factor_unimer: float = 1.0    # как im2latex — клетка готовит к stage 3
    grid_cell_min: int = 20                 # min размер клетки в px
    grid_cell_max: int = 50                 # max размер клетки в px
    grid_intensity_min: int = 160           # min яркость линий сетки (text ~50, paper ~255)
    grid_intensity_max: int = 220           # max яркость линий сетки
    grid_line_jitter: float = 0.04          # дрожание линий: ±jitter × cell_size px
    grid_line_noise: int = 15               # ± шум интенсивности на каждую линию

    # Базовые probability augmentations (умножаются на strength curriculum).
    # При strength=0 ничего не применяется; при strength=1 — полная сила.

    aug_dilate_erode_prob: float = 0.25      # утолщение/утончение штрихов (было 0.4)
    aug_noise_prob: float = 0.4             # gaussian noise (было 0.3)
    aug_noise_sigma: float = 8.0            # stddev шума
    aug_blur_prob: float = 0.3              # gaussian blur (было 0.3)
    aug_brightness_prob: float = 0.4        # яркость/контраст (было 0.3)
    aug_brightness_limit: float = 0.15       # ± relative 0.15
    aug_contrast_limit: float = 0.15         # ± relative 0.15
    aug_affine_prob: float = 0.3            # вероятность scale-down + shear
    aug_affine_rotate_deg: float = 0.0      # БЕЗ rotation: для канваса 128×2800
                                            # поворот 2° даёт 49px вертикального сдвига →
                                            # клипует углы. Нельзя без потери контента.
    aug_affine_shear_deg: float = 5.0       # SHEAR-X вместо rotation: горизонтальный сдвиг
                                            # 128×tan(5°)=11px (vs rotation 49px). Безопасно
                                            # для длинных формул, визуально ≈ поворот страницы.
    aug_affine_scale_range: tuple = (0.93, 1.0)   # SHRINK-ONLY: только уменьшение, без растяжения

    # Расписание elastic: list[(доля_эпох_стадии, p, alpha, sigma)]
    # доля от 0.0 до 1.0 — относительно числа эпох текущей стадии
    elastic_schedule_stage1: list = field(default_factory=lambda: [
        (1.00, 0.2,  8, 4),     # mild elastic с эпохи 1, константой (× factor 0.4 для unimer).
                                # Раньше первые 33% эпох elastic был off — но это вводило сдвиг
                                # распределения после сходимости на чистом и роняло val. См. get_augment_strength.
    ])
    elastic_schedule_stage2: list = field(default_factory=lambda: [
        (1.00, 0.5, 20, 5),     # full strength throughout — synthetic получает 1.0×, im2latex 0.4×
    ])
    elastic_schedule_stage3: list = field(default_factory=lambda: [
        (1.00, 0.3, 10, 5),     # только на replay synthetic
    ])

    # ===== Length Curriculum =====
    # Постепенное расширение допустимой длины формул (только stage 1)
    # list[(доля_эпох_стадии, max_tokens)]
    length_curriculum_stage1: list = field(default_factory=lambda: [
        (1.0, 512), # prev (0.05, 200), (0.10, 280), (0.20, 350), (1.00, 512)
    ])

    # ===== Tokenizer =====
    min_token_freq: int = 2
    tokenizer_max_len: int = 512

    # ===== Beam Search =====
    beam_size: int = 5
    beam_max_len: int = 600         # 2× от тренировочного max — запас на длинные строки
    length_penalty: float = 0.7

    # ===== Slicing (labeling/slicer.py) =====
    slice_max_width: int = 2500
    slice_deskew: bool = True

    slice_detect_dark_threshold: int = 40    # строгая маска: основа сегментации строк
    slice_expand_dark_threshold: int = 100   # мягкая маска: для захвата сирот
    slice_border_margin_px: int = 6

    slice_min_line_height: int = 12
    slice_min_line_width: int = 40

    slice_rlsa_h_kernel_factor: float = 1.0   # горизонтальное CLOSE = factor × median_h
    slice_rlsa_v_kernel_factor: float = 0.1  # малое вертикальное CLOSE для под/надстрочных
    slice_min_cc_area_for_scale: int = 25     # игнорировать шумовые CC при оценке масштаба

    slice_orphan_v_distance_factor: float = 4.0  # × median_h
    slice_orphan_h_tolerance_px: int = 40
    slice_orphan_min_area: int = 7
    slice_orphan_max_height_factor: float = 1.0   # не захватывать крупные CC (своя строка)

    slice_split_height_factor: float = 2.75    # × median_h; ниже — не делить
    slice_split_valley_ratio: float = 0.5    # долина < ratio × пик в профиле строки
    slice_split_min_run_factor: float = 0.10  # мин. длина долины × median_h

    slice_merge_y_overlap_ratio: float = 0.9

    slice_edge_touch_ratio: float = 0.04
    slice_edge_expand_x: int = 20
    slice_edge_expand_y: int = 14
    slice_max_edge_expand_iters: int = 5

    slice_pad_x: int = 20
    slice_pad_y: int = 14

    # ===== Paths =====
    data_dir: str = "data_raw"
    synthetic_dir: str = "data_synthetic"
    cache_dir: str = "data_cache"           # кэш предобработанных .npy тензоров
    checkpoint_dir: str = "checkpoints"
    my_dataset_dir: str = "my_dataset"
    plots_dir: str = "checkpoints/plots"


# ---------------------------------------------------------------------------
# GPU-профили
# ---------------------------------------------------------------------------

_PROFILES: dict[str, dict[str, Any]] = {
    "rtx4060_8gb": {
        # Все дефолтные значения Config уже настроены под RTX 4060 8GB
    },
    "rtx5090_32gb": {
        "d_model": 512,
        "nhead": 16,                    # head_dim = 512/16 = 32 (как у 4060: 256/8=32)
        "num_encoder_layers": 8,
        "num_decoder_layers": 8,
        "dim_feedforward": 2048,
        "max_seq_len": 1024,
        "batch_size": 8, # 32
        "grad_accum_steps": 2,          # effective bs = 64
        "num_workers": 6,              # 16 vCPU выделенного сервера: 14 воркеров + 2 для main/sys
        "amp_dtype": "bfloat16",
        "target_height": 128,           # больше пикселей → лучше мелкие индексы
        "max_width": 2800,              # 32GB позволяет держать тот же max_width что и 4060
        "cnn_channels": (64, 128, 256, 512),
        "synthetic_count": 150_000,
        "latex_templates_count": 2000,
        "synthetic_fonts_count": 10,
        "synthetic_font_sizes": [10, 11, 12, 14, 16],  # добавляем 16pt для крупных формул
        "synthetic_dpi": 250,                           # выше DPI — чётче мелкие индексы
        "augment_strength_max": 1.0,
    },
}


def load_config(profile: str = "rtx4060_8gb", **overrides) -> Config:
    """Загружает GPU-профиль и применяет произвольные overrides.

    Использование:
        config = load_config()                              # RTX 4060 (дефолт)
        config = load_config("rtx5090_32gb")               # RTX 5090
        config = load_config("rtx4060_8gb", dropout=0.2)   # override
    """
    if profile not in _PROFILES:
        raise ValueError(
            f"Неизвестный профиль '{profile}'. Доступные: {list(_PROFILES)}"
        )

    params = dict(_PROFILES[profile])   # копия профиля (не мутируем глобальный dict)
    params.update(overrides)
    return Config(**params)
