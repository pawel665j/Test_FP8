# Регрессия скорости Krea2: W8A8 false → true

Дата записи: 2026-12-30 (замер: 29.12.2026).

## Что замерялось

- Модель: `Muse By Stable Yogi Krea2 V4.0 Extended CIV fp8-scaled C86`
- Размер: `896×1280`
- Шаги: `8`
- CFG: `0.0`
- Промпт: `A cinematic head-and-shoulders portrait, soft diffused daylight, neutral background, 85mm lens, natural skin texture.`
- Seed не влияет на скорость; использовался только для воспроизводимости.
- Условия: прямой запуск `KreaGenerator.generate()` с реальным конфигом модели Muse, `num_images=1`, `auto_view=false`; время — по CUDA events внутри генератора (`elapsed`).

## Результат

| Состояние | `model.w8a8` в конфиге | `elapsed` | W8A8 при загрузке |
|---|---:|---:|---|
| Было | `false` | `39.3s` | `installed=256, alive=0` |
| Стало | `true` | `25.5s` | `installed=256, alive=256, fallen=0` |
| Отдельный контрольный запуск `true` | `true` | `24.6s` | `installed=256, alive=256, fallen=0` |

## Причина

1. Все 12 существующих Krea2-конфигов содержали явное `"w8a8": false`. Возврат дефолта в коде на `true` не перекрывал явное значение в JSON, поэтому генератор продолжал идти по plain-пути.
2. В `krea2_fp8_native._install()` plain-путь (`w8a8=False`) на каждом forward заново деквантит FP8-веса (`m.weight.to(dt)` + умножение на scale) вместо использования FP8-ядра `_scaled_mm`. Это и дало потерю времени.
3. Деквантить все 12.24 GiB FP8-весов один раз в BF16 на GPU0 нельзя: получится около 24 GiB при 16 GiB видеопамяти. Рабочий быстрый путь для этих моделей — `w8a8=true`.

## Что изменено

- В 12 конфигах Krea2 на диске выставлено `"w8a8": true`.
- Код чтения ключа исправен: `krea_generator.py` передаёт `bool(mc.get("w8a8", True))` в `load_krea2_native()`; при `true` загружаются все 256 W8A8-слоёв.
- Явное `false` в конфиге по-прежнему уважается (`config_defaults.get_krea_w8a8()`), но при загрузке KreaGenerator выводит предупреждение о медленном plain-пути.

## Проверка max_sequence_length для Krea2

После подключения `generation.max_sequence_length` к `KreaGenerator.encode_prompt` проверены два значения на том же промпте, модели и режиме 896×1280 / 8 шагов / CFG 0.0:

| `max_sequence_length` | `elapsed` | Комментарий |
|---:|---:|---|
| `2048` | `37.4s` | TE обрабатывает 2048 токенов, потеря ~11.6 с |
| `512` | `25.8s` | родной лимит Krea2Pipeline, скорость восстановлена |
| `512` (финальный прогон с реальным конфигом Muse) | `25.6s` | `W8A8=256/256`, `TE: 27 токенов, лимит 512` |

Поэтому для Krea2 принят дефолт `DEFAULT_MAX_SEQ_KREA2 = 512`, в 12 Krea2-конфигах выставлено `512`; для FLUX2 остаётся `DEFAULT_MAX_SEQ_FLUX2 = 2048`. Если в Krea2 поставить `max_sequence_length: 2048`, скорость снова упадёт примерно на 11.6 с — это проверено тем же промптом и режимом.

## Снимок конфигов до упорядочивания

`reports/configs_snapshot_2026-12-30/` — копия всех 15 конфигов на момент, когда все 12 Krea2 уже имели `w8a8: true`, а 3 FLUX2 ещё не имели `max_sequence_length`.
