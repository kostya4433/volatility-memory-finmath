"""Local entry point; original AI-assisted code, OpenAI tools, 2026-12-08."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

if __name__ == "__main__":
    from volmemory.cli import main
    raise SystemExit(main())
