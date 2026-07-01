"""
twin-pt CLI entry point.

Thin wrapper so the project can still be run as:

    python main.py
    python main.py --id 20958
    python main.py --logout

All actual logic lives in the twin_pt package (see twin_pt/cli.py).
"""

from app.cli import main

if __name__ == "__main__":
    main()
