"""fix_max_seq.py — поднять max_sequence_length в уже созданных конфигах."""
from config_loader import CONFIGS_DIR, load_config, save_config, is_converted
from config_defaults import DEFAULT_MAX_SEQ

for cfg_path in sorted(CONFIGS_DIR.glob("*.json")):
    if "_presets" in cfg_path.name or is_converted(cfg_path.stem):
        continue
    cfg = load_config(cfg_path)
    gen = cfg.setdefault("generation", {})
    old = gen.get("max_sequence_length")
    if old == DEFAULT_MAX_SEQ:
        print(f"[OK] {cfg_path.name}: {old}")
        continue
    gen["max_sequence_length"] = DEFAULT_MAX_SEQ
    save_config(cfg, cfg_path)
    print(f"[~] {cfg_path.name}: {old} -> {DEFAULT_MAX_SEQ}")