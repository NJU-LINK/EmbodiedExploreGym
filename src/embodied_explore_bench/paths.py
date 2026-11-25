"""Locate a benchmark checkout independently of the current directory."""
import os
from pathlib import Path

_root = None


def configure_root(value):
    global _root
    _root = Path(value).expanduser().resolve() if value is not None else None


def benchmark_root():
    configured = os.environ.get('EMBODIED_EXPLORE_BENCH_ROOT')
    root = _root or (Path(configured).expanduser().resolve() if configured else
                    Path(__file__).resolve().parents[2])
    if not all((root / name).is_dir() for name in ('data', 'subtasks', 'envs')):
        raise FileNotFoundError(
            'Benchmark data not found. Use --benchmark-root or set '
            'EMBODIED_EXPLORE_BENCH_ROOT to a benchmark checkout.')
    return root
