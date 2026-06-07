def get_elastic_params(epoch: int, total_epochs: int, schedule: list) -> tuple:
    """
    schedule = [(threshold_ratio, p, alpha, sigma), ...]
    Returns (p, alpha, sigma) for the current epoch.
    """
    ratio = epoch / max(total_epochs, 1)
    for threshold, p, alpha, sigma in schedule:
        if ratio <= threshold:
            return p, alpha, sigma
    return schedule[-1][1], schedule[-1][2], schedule[-1][3]


def get_max_length(epoch: int, total_epochs: int, schedule: list) -> int:
    """Returns the current token length limit from length_curriculum."""
    ratio = epoch / max(total_epochs, 1)
    for threshold, max_len in schedule:
        if ratio <= threshold:
            return max_len
    return schedule[-1][1]


def get_augment_strength(epoch: int, total_epochs: int, max_strength: float) -> float:
    """Constant augmentation strength from epoch 0 (no ramp).

    Раньше был линейный ramp от 0. Но на stage-1 это вводило аугментацию ПОСЛЕ
    того как модель уже сошлась на чистых данных (эпоха 0 → strength 0): модель
    садилась в острый "чистый" минимум, а последующий сдвиг распределения выбивал
    её оттуда и ронял val (val_em пик на эпохе 1, затем монотонный спад). Константа
    с эпохи 0 убирает сдвиг — модель сразу учит робастные признаки. epoch/
    total_epochs оставлены в сигнатуре для совместимости вызова."""
    return max_strength
