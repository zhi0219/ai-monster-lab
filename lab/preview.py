"""Screenshot helper for developers: the page with made-up numbers and no model. `python -m lab.preview`
Uses a throwaway save folder and never touches the real monster."""
import sys
import tempfile
from pathlib import Path


def main():
    import uvicorn
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tests"))
    from test_logic import PROBE, FakeEngine
    from .monster import Monster
    from .server import make_app
    from .settings import HOST, PACKS
    from .store import Store
    app = make_app(Monster(FakeEngine(), Store(Path(tempfile.mkdtemp()), PACKS), PROBE))
    uvicorn.run(app, host=HOST, port=8618, log_level="warning")


main()
