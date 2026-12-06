r"""inspect_krea.py — API готового класса + наличие нужных классов в окружении.
  python inspect_krea.py krea.py qwen_image_diffusers.py
"""
import ast
import importlib
import sys
from pathlib import Path


def dump(path: Path):
    text = path.read_text(encoding="utf-8", errors="replace")
    tree = ast.parse(text)
    print(f"\n== {path.name}")
    imports = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            imports.append(f"{node.module}: {', '.join(a.name for a in node.names)}")
    print("imports:", imports)
    print("backend refs:", sum("backend" in i for i in imports))
    for node in tree.body:
        if not isinstance(node, ast.ClassDef):
            continue
        bases = [ast.unparse(b) for b in node.bases]
        print(f"\nclass {node.name}({', '.join(bases)})")
        for item in node.body:
            if isinstance(item, ast.FunctionDef) and item.name in (
                "__init__", "forward", "encode", "decode", "load", "from_state_dict"
            ):
                print(f"  def {item.name}({ast.unparse(item.args)})")
                if item.name == "forward":
                    src = ast.get_source_segment(text, item) or ""
                    print("  --- forward, первые 60 строк ---")
                    print("\n".join(src.splitlines()[:60]))


def env():
    print("\n== окружение (нативный Krea2)")
    for mod, cls in [
        ("diffusers", "Krea2Pipeline"),
        ("diffusers", "Krea2Transformer2DModel"),
        ("diffusers", "AutoencoderKLQwenImage"),
        ("diffusers", "FlowMatchEulerDiscreteScheduler"),
        ("transformers", "Qwen3VLModel"),
        ("transformers", "AutoTokenizer"),
    ]:
        try:
            m = importlib.import_module(mod)
            print(f"{mod}.{cls}: {'OK' if hasattr(m, cls) else 'MISSING'}")
        except Exception as e:
            print(f"{mod}: FAIL {type(e).__name__}")


if __name__ == "__main__":
    for p in sys.argv[1:]:
        dump(Path(p))
    env()