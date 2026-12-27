import sys

from . import build, rules

ok = build(quiet=False)
print("Rust-ядро:", "собрано" if ok and rules is not None else "нет (план считает на Python)")
sys.exit(0 if ok and rules is not None else 1)
