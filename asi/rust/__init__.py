"""Rust-ядро (шаг 4.57): быстрая проверка ритуалов дверей для плана подцелей.

Собирается само при первом импорте (cargo; pyo3 берётся с crates.io) и кладётся рядом как
_rules*.so. Если собрать не вышло или ASI_RUST=0, rules = None, и план считает на Python:
результат тот же до бита, только медленнее.

    python -m asi.rust          # собрать и проверить
"""

import importlib.machinery
import importlib.util
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = [HERE / "Cargo.toml", HERE / "Cargo.lock", *sorted((HERE / "src").glob("*.rs"))]
LIB = HERE / ("_rules" + importlib.machinery.EXTENSION_SUFFIXES[0])
BUILT = HERE / "target" / "release" / ("lib_rules.dylib" if sys.platform == "darwin" else "lib_rules.so")


def build(quiet=True):
    """Собрать _rules, если его нет или исходники новее. True — готово."""
    newest = max(p.stat().st_mtime for p in SRC if p.exists())
    if LIB.exists() and LIB.stat().st_mtime >= newest:
        return True
    cargo = shutil.which("cargo") or str(Path.home() / ".cargo" / "bin" / "cargo")
    env = dict(os.environ, PYO3_PYTHON=sys.executable)
    try:
        r = subprocess.run([cargo, "build", "--release", "--quiet"], cwd=HERE, env=env,
                           capture_output=True, text=True, timeout=600)
    except (OSError, subprocess.SubprocessError) as e:
        if not quiet:
            print("сборка не удалась:", e, file=sys.stderr)
        return False
    if r.returncode != 0 or not BUILT.exists():
        if not quiet:
            print(r.stderr, file=sys.stderr)
        return False
    tmp = LIB.with_name(LIB.name + f".{os.getpid()}.tmp")
    shutil.copyfile(BUILT, tmp)
    os.replace(tmp, LIB)                     # атомарно: параллельные сборки не мешают
    return True


def _load():
    if os.environ.get("ASI_RUST", "1") == "0":
        return None
    try:
        if not build():
            return None
        spec = importlib.util.spec_from_file_location("asi.rust._rules", LIB)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:                        # нет cargo, другая платформа — Python
        return None


rules = _load()
