import sys

for s in (sys.stdout, sys.stderr):
    s.reconfigure(encoding="utf-8", errors="replace")

from .get_model import main as get_model
from .server import main

get_model()
main()
