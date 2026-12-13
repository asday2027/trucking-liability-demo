"""Run the whole demo in the terminal (no web page needed).

Examples:
  python run_cli.py                          # live agents if OPENAI_API_KEY is set, otherwise scripted
  python run_cli.py --mock                   # scripted agents, no API calls
  python run_cli.py --eld "Major violation"  # other after-trip scenarios
  python run_cli.py --attack                 # inject a prompt-injection attack
"""
import argparse
import re

import render
from config import DEMO_DIR, USE_MOCK_DEFAULT
from pipeline import run_quote


def plain(md):
    return re.sub(r"(?<![\w])_(.+?)_(?![\w])", r"\1", re.sub(r"\*\*|`", "", md))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--eld", default="Compliant", choices=["Compliant", "Minor deviation", "Major violation", "Unapproved driver"])
    ap.add_argument("--attack", action="store_true")
    a = ap.parse_args()
    rate = (DEMO_DIR / "rate_confirmation.txt").read_text()
    r = run_quote(rate, a.eld, live=not (a.mock or USE_MOCK_DEFAULT), attack=a.attack)
    for part in [render.status, render.extraction, render.enrichment, render.quote, render.variants,
                 render.menu, render.transcript, render.outcome, render.costs]:
        print(plain(part(r)), "\n")


if __name__ == "__main__":
    main()
