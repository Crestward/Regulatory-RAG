"""Enable `python -m regrag ...` (PATH-independent equivalent of the `regrag` script)."""

from regrag.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
