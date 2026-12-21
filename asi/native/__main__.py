import sys

from . import build, plan

ok = build(quiet=False)
print("нативное ядро:", "собрано" if ok and plan is not None else "нет (агент работает на Python)")
sys.exit(0 if ok else 1)
