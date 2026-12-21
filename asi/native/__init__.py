"""Нативное ядро (C++): быстрые части плана агента.

Собирается само при первом импорте (g++ и заголовки Python — больше ничего не нужно)
и кладётся рядом как _plan*.so. Если собрать не вышло или ASI_NATIVE=0, plan = None,
и агент считает всё на Python, как раньше: результат тот же до бита, только медленнее.

    python -m asi.native        # собрать и проверить
"""

import importlib.machinery
import importlib.util
import os
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "plan.cpp"
LIB = HERE / ("_plan" + importlib.machinery.EXTENSION_SUFFIXES[0])


def build(quiet=True):
    """Собрать _plan из plan.cpp, если его нет или исходник новее. True — готово."""
    if LIB.exists() and LIB.stat().st_mtime >= SRC.stat().st_mtime:
        return True
    cxx = os.environ.get("CXX", "g++")
    fd, tmp = tempfile.mkstemp(suffix=".so", dir=HERE)
    os.close(fd)
    # -ffp-contract=off: без слияния a*b+c в одну операцию — округления как в Python
    cmd = [cxx, "-O2", "-std=c++17", "-ffp-contract=off", "-shared", "-fPIC",
           "-I", sysconfig.get_paths()["include"], str(SRC), "-o", tmp]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    except (OSError, subprocess.SubprocessError) as e:
        os.unlink(tmp)
        if not quiet:
            print("сборка не удалась:", e, file=sys.stderr)
        return False
    if r.returncode != 0:
        os.unlink(tmp)
        if not quiet:
            print(r.stderr, file=sys.stderr)
        return False
    os.replace(tmp, LIB)                     # атомарно: параллельные сборки не мешают
    return True


def _load():
    if os.environ.get("ASI_NATIVE", "1") == "0":
        return None
    try:
        if not build():
            return None
        spec = importlib.util.spec_from_file_location("asi.native._plan", LIB)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception:                        # нет компилятора, другая платформа — Python
        return None


plan = _load()
