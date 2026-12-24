"""CLI Benchmark Adapter — Proposed Adaptive VAIDH System (common/check.py compatible)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from vaidh.runtime import run_cli_adapter

if __name__ == "__main__":
    run_cli_adapter("proposed")
