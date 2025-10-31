"""
Common utilities.
"""
from __future__ import annotations
import argparse
from pathlib import Path
from typing import Iterable, Tuple, List

def str2bool(v: str) -> bool:
    return str(v).lower() in {"1", "true", "yes", "y"}

def ensure_dir(p: Path | str) -> Path:
    p = Path(p)
    p.mkdir(parents=True, exist_ok=True)
    return p

def parse_source_arg(s: str) -> Path:
    p = Path(s)
    if not p.exists():
        raise FileNotFoundError(f"Source not found: {p}")
    return p

def add_common_io_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--source", type=str, required=True, help="Image/video path or folder")
    parser.add_argument("--save", action="store_true", help="Save outputs to runs/")
    parser.add_argument("--show", action="store_true", help="Show windows (if GUI available)")
