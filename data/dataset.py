import random

import numpy as np
import torch
from torch.utils.data import (
    ConcatDataset, DataLoader, Dataset, Sampler,
)

from config import Config
from data.cache import load_manifest as _load_manifest
from data.preprocess import apply_augmentations, to_tensor
from data.tokenizer import LaTeXTokenizer, PAD_ID


class _CachedDataset(Dataset):
    """Base class: reads preprocessed uint8 .npy arrays from data_cache/."""
    dataset_type: str = ""

    def __init__(self, entries: list[dict]) -> None:
        self.samples: list[tuple[str, str]] = [(e["npy_path"], e["formula"]) for e in entries]
        self.lengths: list[int] = [e["length"] for e in entries]
        # Ширина препроцессенной картинки — для вторичной сортировки в
        # BucketBatchSampler (батчи однородны по ширине → encoder не считает
        # белый паддинг). 0 если ключа нет — graceful degradation.
        self.widths: list[int] = [e.get("width", 0) for e in entries]
        # updated by train.py before each epoch
        self.elastic_p: float = 0.0
        self.elastic_alpha: int = 0
        self.elastic_sigma: int = 0
        self.strength: float = 0.0
        self.max_length: int = 512
        # Per-dataset elastic multiplier. Устанавливается build_multi_dataloaders
        # из config.elastic_factor_<dataset_type>.
        self.elastic_factor: float = 1.0
        # Per-dataset grid_aug. effective_prob = grid_aug_prob × grid_aug_factor.
        self.grid_aug_prob: float = 0.0
        self.grid_aug_factor: float = 1.0
        # Все остальные aug-параметры (probabilities + magnitudes из config).
        # Заполняется в build_multi_dataloaders. Дефолт — пустой dict (= захардкоженные defaults).
        self.aug_kwargs: dict = {}

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, str]:
        npy_path, formula = self.samples[idx]
        img = np.load(npy_path)
        img = apply_augmentations(
            img, self.dataset_type,
            self.elastic_p, self.elastic_alpha, self.elastic_sigma, self.strength,
            elastic_factor=self.elastic_factor,
            grid_aug_prob=self.grid_aug_prob * self.grid_aug_factor,
            **self.aug_kwargs,
        )
        return to_tensor(img), formula


class Im2LatexDataset(_CachedDataset):
    dataset_type = "im2latex"

    def __init__(self, cache_dir: str, split: str = "train", max_length: int = 512) -> None:
        entries = _load_manifest(cache_dir, "im2latex")
        entries = [e for e in entries if e.get("split", "train") == split]
        super().__init__(entries)
        self.max_length = max_length


_VAL_MIN_TOKEN_LEN = 20
"""Минимальная длина в токенах для validate split.

UniMER-1M validate (из adapt_unimer.py stratified sample) на ~44% состоит из
formulas <20 tokens — `$$x$$`, `$$\\phi$$`, `$$R$$`. На этих модель обёртывает
в `\\begin{array}{r}{X}\\end{array}` (семантически correct, EM-fails), что
систематически валит val_em до ~0 и завышает val_cer до ~12 на early epochs.

Фильтр применяется ТОЛЬКО к validate (train оставляется как есть — короткие
formulas нужны модели для context coverage). Test тоже не фильтруется —
UniMER-Test это benchmark с собственным distribution, его оставляем как есть
для сравнения с literature.
"""


class UnimerDataset(_CachedDataset):
    """UniMER-1M (печатные формулы). Заменяет im2latex в роли stage-1 pretrain.

    Манифест содержит train/validate/test splits (заданы adapt_unimer.py:
    train/validate из UniMER-1M, test из UniMER-Test). Структура идентична
    Im2LatexDataset — единственное отличие dataset_type для per-dataset
    augmentation факторов.
    """
    dataset_type = "unimer"

    def __init__(self, cache_dir: str, split: str = "train", max_length: int = 512) -> None:
        entries = _load_manifest(cache_dir, "unimer")
        entries = [e for e in entries if e.get("split", "train") == split]
        if split == "validate":
            entries = [e for e in entries if e.get("length", 0) >= _VAL_MIN_TOKEN_LEN]
        super().__init__(entries)
        self.max_length = max_length


class SyntheticDataset(_CachedDataset):
    dataset_type = "synthetic"

    def __init__(self, cache_dir: str, split: str = "train",
                 max_length: int = 512) -> None:
        entries = _load_manifest(cache_dir, "synthetic")
        entries = [e for e in entries if e.get("split", "train") == split]
        if split == "validate":
            entries = [e for e in entries if e.get("length", 0) >= _VAL_MIN_TOKEN_LEN]
        super().__init__(entries)
        self.max_length = max_length


class HandwrittenDataset(_CachedDataset):
    dataset_type = "handwritten"

    def __init__(self, cache_dir: str, split: str = "train") -> None:
        entries = _load_manifest(cache_dir, "handwritten")
        entries = sorted(entries, key=lambda e: e["npy_path"])  # deterministic order
        n_train = int(len(entries) * 0.8)
        entries = entries[:n_train] if split == "train" else entries[n_train:]
        super().__init__(entries)


class BucketBatchSampler(Sampler):
    """Groups samples by formula length. Shrinks batch size for very long sequences."""

    def __init__(self, dataset: _CachedDataset, base_batch_size: int, shuffle: bool = True) -> None:
        self.dataset = dataset
        self.base_batch_size = base_batch_size
        self.shuffle = shuffle
        self.lengths = dataset.lengths
        self.widths = dataset.widths
        self.current_max_length: int = dataset.max_length  # updated by train.py each epoch

    def _get_dynamic_batch_size(self, max_len: int) -> int:
        if max_len > 800:
            return max(1, self.base_batch_size // 8)
        elif max_len > 500:
            return max(1, self.base_batch_size // 4)
        elif max_len > 300:
            return max(1, self.base_batch_size // 2)
        return self.base_batch_size

    def _generate_batches(self) -> list[list[int]]:
        indices = [i for i in range(len(self.dataset)) if self.lengths[i] <= self.current_max_length]

        # Двухуровневая сортировка:
        #   primary   — длина формулы, квантованная в бакеты по LEN_BUCKET
        #               токенов (внутри бакета длины "одинаковы" для целей
        #               паддинга токенов — сохраняет старое поведение).
        #   secondary — ширина картинки: батч получается однородным по ширине,
        #               collate паддит до близкого max_w, encoder/CNN не тратят
        #               compute на белый паддинг.
        # Шум на обоих уровнях сохраняет перемешивание батчей между эпохами.
        LEN_BUCKET = 32
        if self.shuffle:
            keyed = {
                i: (
                    int((self.lengths[i] + random.uniform(-16, 16)) // LEN_BUCKET),
                    self.widths[i] + random.uniform(-30, 30),
                )
                for i in indices
            }
            indices.sort(key=lambda i: keyed[i])
        else:
            # Детерминированно: длина, затем ширина.
            indices.sort(key=lambda i: (self.lengths[i], self.widths[i]))

        batches: list[list[int]] = []
        current_batch: list[int] = []
        current_max_len = 0

        for idx in indices:
            current_max_len = max(current_max_len, self.lengths[idx])
            current_batch.append(idx)
            if len(current_batch) >= self._get_dynamic_batch_size(current_max_len):
                batches.append(current_batch)
                current_batch = []
                current_max_len = 0

        if current_batch:
            batches.append(current_batch)

        return batches

    def __iter__(self):
        batches = self._generate_batches()
        if self.shuffle:
            random.shuffle(batches)
            for batch in batches:
                random.shuffle(batch)
                yield batch
        else:
            # Fixed-seed shuffle of batch ORDER so val sampling (n_em_batches,
            # val_limit_batches) sees a representative length mix instead of
            # only the shortest sequences. Within-batch order kept.
            rng = random.Random(0)
            rng.shuffle(batches)
            yield from batches

    def __len__(self) -> int:
        # Restore global RNG state after the call so __len__ has no side effects.
        saved = random.getstate()
        n = len(self._generate_batches())
        random.setstate(saved)
        return n


class MultiBucketBatchSampler(Sampler):
    """Bucketing для ConcatDataset с weighted mixing батчей (stages 2/3).

    Каждый sub-датасет получает свой BucketBatchSampler — внутри одного батча
    длины однородны и dynamic batch size работает как в stage 1. На уровне
    эпохи батчи разных sub-датасетов чередуются weighted-round-robin'ом
    согласно `weights`, поэтому соотношение датасетов в эпохе соответствует
    конфигу (`dataset_weights_stage2/3`).

    Эпоха = sum(natural_batches) — суммарное число батчей всех sub-sampler'ов.
    Каждая sub-серия растягивается через цикл (re-generate с новым shuffle)
    или урезается до своей квоты `total_n * weight[i]`, так что меньшие
    датасеты НЕ становятся узким горлышком. Это нужно особенно для stage 3
    (маленький handwritten + большая synthetic replay): handwritten циклится,
    чтобы веса {0.6, 0.4} держались на протяжении всей эпохи.

    Атрибут current_max_length проксируется на все sub-samplers — совместимо
    с apply_curriculum (если когда-нибудь включим length curriculum в stage 2/3).
    """

    def __init__(self,
                 named_datasets: list[tuple[str, "_CachedDataset"]],
                 weights: dict[str, float],
                 base_batch_size: int,
                 shuffle: bool = True) -> None:
        self.named = named_datasets
        self.shuffle = shuffle
        self.sub_samplers: list[BucketBatchSampler] = []
        self.offsets: list[int] = []
        self.sub_weights: list[float] = []
        offset = 0
        for name, ds in named_datasets:
            self.sub_samplers.append(BucketBatchSampler(ds, base_batch_size, shuffle=shuffle))
            self.offsets.append(offset)
            offset += len(ds)
            self.sub_weights.append(weights.get(name, 0.0))
        s = sum(self.sub_weights)
        if s <= 0:
            raise ValueError(
                f"MultiBucketBatchSampler: сумма весов должна быть > 0, "
                f"получено {weights} для датасетов {[n for n, _ in named_datasets]}"
            )
        self.sub_weights = [w / s for w in self.sub_weights]

    # current_max_length прокси: apply_curriculum пишет в .batch_sampler.current_max_length;
    # для multi-sampler рассылаем на все sub'ы.
    @property
    def current_max_length(self) -> int:
        return max(s.current_max_length for s in self.sub_samplers)

    @current_max_length.setter
    def current_max_length(self, val: int) -> None:
        for s in self.sub_samplers:
            s.current_max_length = val

    def _generate_extended_lists(self) -> list[list[list[int]]]:
        # Натуральные батчи каждого sub-sampler'а (индексы в global ConcatDataset).
        natural: list[list[list[int]]] = []
        for sampler, offset in zip(self.sub_samplers, self.offsets):
            raw = sampler._generate_batches()
            natural.append([[idx + offset for idx in b] for b in raw])

        total_n = sum(len(lst) for lst in natural)
        targets = [int(round(total_n * w)) for w in self.sub_weights]
        # Корректируем округление чтобы sum(targets) == total_n.
        diff = total_n - sum(targets)
        if diff != 0:
            i = max(range(len(targets)), key=lambda i: targets[i])
            targets[i] += diff

        extended: list[list[list[int]]] = []
        for sub_idx, (lst, target) in enumerate(zip(natural, targets)):
            if target <= 0:
                extended.append([])
                continue
            if len(lst) >= target:
                # Урезаем избыточный sub. shuffle уже сделан в BucketBatchSampler если shuffle=True,
                # дополнительное перемешивание не нужно.
                extended.append(lst[:target])
                continue
            # target > len(lst) — цикл с пере-shuffle.
            acc: list[list[int]] = list(lst)
            sampler = self.sub_samplers[sub_idx]
            offset = self.offsets[sub_idx]
            while len(acc) < target:
                more_raw = sampler._generate_batches()
                more = [[idx + offset for idx in b] for b in more_raw]
                if not more:
                    break  # пустой датасет — защита от бесконечного цикла
                acc.extend(more)
            extended.append(acc[:target])
        return extended

    @staticmethod
    def _weighted_interleave(lists: list[list[list[int]]]) -> list[list[int]]:
        """Round-robin: на каждом шаге выбираем sub-list с наименьшим
        consumed/target_size. После выравнивания target'ов под веса этот
        порядок даёт output_ratio == weights."""
        n = len(lists)
        pointers = [0] * n
        totals = [len(lst) for lst in lists]
        weights_for_pick = [max(t, 1) for t in totals]
        consumed = [0] * n
        output: list[list[int]] = []
        while any(pointers[i] < totals[i] for i in range(n)):
            cands = [i for i in range(n) if pointers[i] < totals[i]]
            best = min(cands, key=lambda i: consumed[i] / weights_for_pick[i])
            output.append(lists[best][pointers[best]])
            pointers[best] += 1
            consumed[best] += 1
        return output

    def __iter__(self):
        extended = self._generate_extended_lists()
        batches = self._weighted_interleave(extended)
        if self.shuffle:
            for batch in batches:
                random.shuffle(batch)
                yield batch
        else:
            yield from batches

    def __len__(self) -> int:
        saved = random.getstate()
        extended = self._generate_extended_lists()
        n = sum(len(lst) for lst in extended)
        random.setstate(saved)
        return n


class CollateFunction:
    # Bucket-padding для совместимости с torch.compile:
    # без бакетов BucketBatchSampler даёт ~30-50 уникальных ширин и длин →
    # каждая форма рекомпилируется (cache_size_limit ловится). С бакетами —
    # ровно len(WIDTH_BUCKETS) × len(TGT_BUCKETS) уникальных пар форм.
    # Бакеты подобраны под распределение im2latex (median width≈400, p95≈1200)
    # с лёгкими «лестничками» в часто используемом диапазоне.
    WIDTH_BUCKETS: tuple[int, ...] = (256, 384, 512, 768, 1024, 1536, 2048, 2800)
    TGT_BUCKETS:   tuple[int, ...] = (64, 96, 128, 192, 256, 384, 512)

    def __init__(self, tokenizer: LaTeXTokenizer, max_len: int = 512) -> None:
        self.tokenizer = tokenizer
        self.max_len = max_len

    @staticmethod
    def _bucket_up(value: int, buckets: tuple[int, ...]) -> int:
        """Округляет вверх до ближайшего бакета (последний бакет — потолок)."""
        for b in buckets:
            if value <= b:
                return b
        return buckets[-1]

    def __call__(
        self, batch: list[tuple[torch.Tensor, str]],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Возвращает (images, src_key_padding_mask, tgt_ids).

        - images: [B, 1, max_h, max_w] — паддинг справа значением 1.0 (белый).
          max_w округлён вверх до WIDTH_BUCKETS для стабильности torch.compile.
        - src_key_padding_mask: [B, max_w] — True там, где пиксельный паддинг
          (нужно энкодеру, чтобы cross-attn декодера не attend'ил к шуму).
          Маска по высоте не делается: после CNN высота схлопывается в 1
          через AdaptiveAvgPool2d, поэтому вертикальный паддинг безвреден.
        - tgt_ids: [B, real_max_len] — токены с PAD'ами в конце.
          real_max_len округлён вверх до TGT_BUCKETS.
        """
        max_h = max(img.shape[1] for img, _ in batch)
        natural_w = max(img.shape[2] for img, _ in batch)
        max_w = self._bucket_up(natural_w, self.WIDTH_BUCKETS)

        batch_max_tok = max(len(self.tokenizer.tokenize(f)) for _, f in batch)
        natural_len = min(self.max_len, batch_max_tok + 2)
        real_max_len = min(self.max_len,
                           self._bucket_up(natural_len, self.TGT_BUCKETS))

        B = len(batch)
        src_kpm = torch.zeros(B, max_w, dtype=torch.bool)

        images, encoded_formulas = [], []
        for i, (image, formula) in enumerate(batch):
            _, h, w = image.shape
            if w < max_w:
                src_kpm[i, w:] = True
            if max_w - w > 0 or max_h - h > 0:
                image = torch.nn.functional.pad(image, (0, max_w - w, 0, max_h - h), value=1.0)
            images.append(image)
            encoded_formulas.append(self.tokenizer.encode(formula, max_len=real_max_len))

        tgt_ids = torch.tensor(encoded_formulas, dtype=torch.long)
        return torch.stack(images), src_kpm, tgt_ids


def _apply_dataset_factors(config: Config, dataset: "_CachedDataset", is_train: bool = True) -> None:
    """Установить per-dataset факторы и aug-параметры из конфига.

    is_train=False для val/test: grid_aug_prob=0, чтобы метрики были
    воспроизводимы между эпохами и измеряли target distribution без
    синтетических искажений.
    """
    elastic_map = {
        "im2latex":    config.elastic_factor_im2latex,
        "synthetic":   config.elastic_factor_synthetic,
        "handwritten": config.elastic_factor_handwritten,
        "unimer":      config.elastic_factor_unimer,
    }
    grid_map = {
        "im2latex":    config.grid_aug_factor_im2latex,
        "synthetic":   config.grid_aug_factor_synthetic,
        "handwritten": config.grid_aug_factor_handwritten,
        "unimer":      config.grid_aug_factor_unimer,
    }
    dataset.elastic_factor = elastic_map.get(dataset.dataset_type, 1.0)
    dataset.grid_aug_factor = grid_map.get(dataset.dataset_type, 1.0)
    dataset.grid_aug_prob = config.grid_aug_prob if is_train else 0.0

    # Остальные aug-параметры — общие для всех датасетов.
    dataset.aug_kwargs = {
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


# Backward-compat alias (если где-то осталось старое имя)
_apply_elastic_factor = _apply_dataset_factors


def _worker_init_fn(worker_id: int) -> None:
    """Seed numpy per-worker. PyTorch seeds random/torch automatically but not numpy."""
    seed = (torch.initial_seed() + worker_id) % (2**32)
    np.random.seed(seed)


def _make_loader_kwargs(config: Config, collate_fn: CollateFunction) -> dict:
    # persistent_workers НЕ используем: воркеры форкаются на первой итерации и
    # держат snapshot датасета — curriculum-апдейты elastic_p/strength из main
    # никогда не доходят до них. Респавн каждую эпоху подхватывает актуальные
    # значения и заодно ресидит numpy через worker_init_fn.
    kwargs: dict = {
        "collate_fn": collate_fn,
        "num_workers": config.num_workers,
        "pin_memory": True,
    }
    if config.num_workers > 0:
        kwargs["prefetch_factor"] = config.prefetch_factor
        kwargs["worker_init_fn"] = _worker_init_fn
    return kwargs


# Доступные датасеты для stage 1. Раньше тут был "печатный pretrain" с одним
# датасетом; теперь stage 1 multi-dataset (unimer + synthetic) с MultiBucketBatchSampler.
# synthetic добавлен сюда чтобы build_multi_dataloaders мог его инстанцировать.
_STAGE1_DATASETS: dict[str, type[_CachedDataset]] = {
    "im2latex":  Im2LatexDataset,
    "unimer":    UnimerDataset,
    "synthetic": SyntheticDataset,
}

# Stage 2 / 3 поддерживают комбинации датасетов через config.datasets_stage2/3.
# Раньше stage 2 хардкодил Im2LatexDataset + SyntheticDataset (теряли возможность
# подключить UniMER без правок кода). Теперь — lookup как у stage 1.
_STAGE2_DATASETS: dict[str, type[_CachedDataset]] = {
    "unimer":    UnimerDataset,
    "im2latex":  Im2LatexDataset,    # резерв на случай возврата
    "synthetic": SyntheticDataset,
}
_STAGE3_DATASETS: dict[str, type[_CachedDataset]] = {
    "handwritten": HandwrittenDataset,
    "synthetic":   SyntheticDataset,
}


def _make_train_dataset(name: str, cache_dir: str, max_length: int = 512) -> "_CachedDataset":
    """Унифицированная фабрика train-датасета по имени. Все *Dataset классы
    теперь принимают split и max_length — единый интерфейс. HandwrittenDataset
    не имеет max_length (на нём не нужен truncation), поэтому отдельная ветка."""
    cls = _STAGE1_DATASETS.get(name) or _STAGE2_DATASETS.get(name) or _STAGE3_DATASETS.get(name)
    if cls is None:
        raise ValueError(f"unknown dataset {name!r}")
    if cls is HandwrittenDataset:
        return cls(cache_dir, split="train")
    return cls(cache_dir, split="train", max_length=max_length)


def _make_val_dataset(name: str, cache_dir: str) -> "_CachedDataset":
    """Унифицированная фабрика val-датасета по имени. synthetic теперь имеет
    split (через hash в prepare_data) — используем split='validate'."""
    cls = _STAGE1_DATASETS.get(name) or _STAGE2_DATASETS.get(name) or _STAGE3_DATASETS.get(name)
    if cls is None:
        raise ValueError(f"unknown dataset {name!r}")
    if cls is HandwrittenDataset:
        return cls(cache_dir, split="val")
    return cls(cache_dir, split="validate")


def build_multi_dataloaders(
    config: Config,
    tokenizer: LaTeXTokenizer,
    stage: int,
) -> tuple[DataLoader, DataLoader, DataLoader | None]:
    """
    stage=1: union(config.datasets_stage1) — обычно unimer + synthetic.
             MultiBucketBatchSampler (bucketing + weighted mixing) для train/val/test.
             test_loader формируется из split='test' всех датасетов (unimer + synthetic).
    stage=2: union(config.datasets_stage2) — опциональный fine-tune (по умолчанию
             тоже unimer + synthetic, но используется редко). val на смеси обоих.
    stage=3: handwritten + synthetic replay. MultiBucketBatchSampler с циклом по handwritten
             (он мал → пересматривается каждую эпоху чтобы соотношение весов держалось).
             val на handwritten 'val' split.

    Returns (train_loader, val_loader, test_loader). test_loader is None for stages 2 and 3.
    """
    collate_fn = CollateFunction(tokenizer, max_len=config.tokenizer_max_len)
    kw = _make_loader_kwargs(config, collate_fn)
    val_bs = config.val_batch_size or config.batch_size

    if stage == 1:
        # Multi-dataset stage 1: unimer + synthetic смешиваются weighted-round-robin'ом.
        # Без отдельного pretrain на чистом unimer — joint vocab фиксирован, форматы
        # унифицированы, bucketing держит длинные/короткие отдельно. См. config.datasets_stage1.
        train_named: list[tuple[str, _CachedDataset]] = []
        val_named:   list[tuple[str, _CachedDataset]] = []
        test_named:  list[tuple[str, _CachedDataset]] = []
        for name in config.datasets_stage1:
            if name not in _STAGE1_DATASETS:
                raise ValueError(
                    f"datasets_stage1 содержит {name!r} — не поддержано для stage 1. "
                    f"Доступно: {list(_STAGE1_DATASETS)}"
                )
            cls = _STAGE1_DATASETS[name]
            tr_ds = cls(config.cache_dir, split="train", max_length=config.tokenizer_max_len)
            va_ds = cls(config.cache_dir, split="validate")
            te_ds = cls(config.cache_dir, split="test")
            _apply_elastic_factor(config, tr_ds, is_train=True)
            _apply_elastic_factor(config, va_ds, is_train=False)
            _apply_elastic_factor(config, te_ds, is_train=False)
            train_named.append((name, tr_ds))
            val_named.append((name, va_ds))
            test_named.append((name, te_ds))

        weights = config.dataset_weights_stage1

        combined_train = ConcatDataset([ds for _, ds in train_named])
        train_loader = DataLoader(
            combined_train,
            batch_sampler=MultiBucketBatchSampler(
                train_named, weights, config.batch_size, shuffle=True,
            ),
            **kw,
        )

        # Val/test: shuffle=False для детерминированной оценки. MultiBucket
        # интерливит батчи unimer/synthetic пропорционально весам, чтобы
        # n_em_batches покрывал оба распределения.
        # Фильтруем пустые подмножества — если synthetic ещё не имеет validate
        # split (legacy cache), MultiBucket иначе крашится на пустом sub-dataset.
        val_nonempty = [(n, d) for n, d in val_named if len(d) > 0]
        if not val_nonempty:
            raise RuntimeError("Все val-подмножества пусты — нечем валидировать.")
        val_loader = DataLoader(
            ConcatDataset([d for _, d in val_nonempty]),
            batch_sampler=MultiBucketBatchSampler(
                val_nonempty, weights, val_bs, shuffle=False,
            ),
            **kw,
        )

        test_nonempty = [(n, d) for n, d in test_named if len(d) > 0]
        if test_nonempty:
            test_loader = DataLoader(
                ConcatDataset([d for _, d in test_nonempty]),
                batch_sampler=MultiBucketBatchSampler(
                    test_nonempty, weights, val_bs, shuffle=False,
                ),
                **kw,
            )
        else:
            test_loader = None

        return train_loader, val_loader, test_loader

    if stage == 2:
        # Динамическая сборка из config.datasets_stage2 через lookup.
        # Раньше тут был хардкод Im2LatexDataset+SyntheticDataset — крашилось
        # без im2latex кэша. Теперь подхватывает {"unimer","synthetic"} напрямую.
        train_named: list[tuple[str, _CachedDataset]] = []
        val_named:   list[tuple[str, _CachedDataset]] = []
        for name in config.datasets_stage2:
            if name not in _STAGE2_DATASETS:
                raise ValueError(
                    f"datasets_stage2 содержит {name!r} — не поддержано. "
                    f"Доступно: {list(_STAGE2_DATASETS)}"
                )
            ds = _make_train_dataset(name, config.cache_dir, max_length=config.tokenizer_max_len)
            _apply_elastic_factor(config, ds, is_train=True)
            train_named.append((name, ds))

            vds = _make_val_dataset(name, config.cache_dir)
            _apply_elastic_factor(config, vds, is_train=False)
            val_named.append((name, vds))

        combined = ConcatDataset([ds for _, ds in train_named])
        train_loader = DataLoader(
            combined,
            batch_sampler=MultiBucketBatchSampler(
                train_named, config.dataset_weights_stage2, config.batch_size, shuffle=True,
            ),
            **kw,
        )

        # Val: смешанный из обоих датасетов в той же пропорции что train.
        # Так validate() видит и unimer и synthetic — иначе метрики оптимизировались
        # бы только под unimer, маскируя слабости на synthetic.
        # shuffle=False → детерминированный порядок: батчи unimer и synthetic
        # интерливятся, n_em_batches покрывает оба распределения.
        val_nonempty = [(n, d) for n, d in val_named if len(d) > 0]
        if not val_nonempty:
            raise RuntimeError("Все val-подмножества пусты — нечем валидировать.")
        val_loader = DataLoader(
            ConcatDataset([d for _, d in val_nonempty]),
            batch_sampler=MultiBucketBatchSampler(
                val_nonempty, config.dataset_weights_stage2, val_bs, shuffle=False,
            ),
            **kw,
        )
        return train_loader, val_loader, None

    if stage == 3:
        # Аналогично stage 2 — динамическая сборка через _STAGE3_DATASETS.
        # handwritten мал → веса заставляют MultiBucketBatchSampler циклить его
        # на каждой эпохе, чтобы соотношение {handwritten, synthetic} держалось.
        train_named: list[tuple[str, _CachedDataset]] = []
        for name in ("handwritten", "synthetic"):  # порядок фиксирован: handwritten primary
            if name not in _STAGE3_DATASETS:
                continue
            ds = _make_train_dataset(name, config.cache_dir, max_length=config.tokenizer_max_len)
            _apply_elastic_factor(config, ds, is_train=True)
            train_named.append((name, ds))
        hw_val_ds = HandwrittenDataset(config.cache_dir, split="val")
        _apply_elastic_factor(config, hw_val_ds, is_train=False)

        combined = ConcatDataset([ds for _, ds in train_named])
        train_loader = DataLoader(
            combined,
            batch_sampler=MultiBucketBatchSampler(
                train_named, config.dataset_weights_stage3, config.batch_size, shuffle=True,
            ),
            **kw,
        )
        val_loader = DataLoader(hw_val_ds, batch_sampler=BucketBatchSampler(hw_val_ds, val_bs, shuffle=False), **kw)
        return train_loader, val_loader, None

    raise ValueError(f"stage должен быть 1, 2 или 3, получено: {stage}")
