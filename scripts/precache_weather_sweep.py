#!/usr/bin/env python3
"""Pre-generate the seeded synthetic weather sweep as lossless PNGs in parallel on CPU.

Writes <cache-dir>/<condition>_s<level>/<dataset_idx:05d>.png for every selected
Cityscapes image, condition, and severity, using exactly the corruption that
scripts/eval.py applies (seed = --sweep-seed + dataset index). scripts/eval.py
--sweep-cache-dir then loads these files instead of running albumentations.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import ModuleType

from weather_seg.augment import SWEEP_CONDITIONS
from weather_seg.augment.sweep_cache import (
    check_or_write_cache_meta,
    save_sweep_image,
    sweep_cache_path,
)
from weather_seg.augment.weather import apply_severity_corruption
from weather_seg.data import CityscapesDataset

SWEEP_SEVERITIES: tuple[str, ...] = ("mild", "moderate", "severe")
_EVAL: ModuleType | None = None


def _eval_module() -> ModuleType:
    """Load scripts/eval.py so subset selection matches evaluation exactly."""
    global _EVAL
    if _EVAL is None:
        path = Path(__file__).resolve().parent / "eval.py"
        spec = importlib.util.spec_from_file_location("weather_seg_eval_cli", path)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _EVAL = module
    return _EVAL


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--split", type=str, default="validation")
    parser.add_argument(
        "--cache-dir", "--sweep-cache-dir", dest="cache_dir", type=Path, required=True
    )
    parser.add_argument("--sweep-seed", type=int, default=2026)
    parser.add_argument("--sweep-max-images", type=int, default=None)
    parser.add_argument("--subset-indices", type=Path, default=None)
    parser.add_argument("--sweep-conditions", nargs="+", choices=SWEEP_CONDITIONS, default=None)
    parser.add_argument("--sweep-severities", nargs="+", choices=SWEEP_SEVERITIES, default=None)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(8, os.cpu_count() or 1),
        help="CPU worker processes (default: min(8, CPU count)).",
    )
    parser.add_argument(
        "--overwrite", action="store_true", help="Regenerate files that already exist."
    )
    return parser.parse_args(argv)


_WORKER_DS: CityscapesDataset | None = None


def _init_worker(data_dir: str, split: str) -> None:
    global _WORKER_DS
    _WORKER_DS = CityscapesDataset(root=data_dir, split=split)


def _cache_one(job: tuple[int, str, str, int, str, bool]) -> bool:
    idx, condition, severity, seed, cache_dir, overwrite = job
    path = sweep_cache_path(cache_dir, condition, severity, idx)
    if path.is_file() and not overwrite:
        return False
    assert _WORKER_DS is not None
    image = _WORKER_DS[idx].image
    corrupted = apply_severity_corruption(
        image, condition=condition, severity=severity, seed=seed + idx
    )
    save_sweep_image(path, corrupted)
    return True


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.workers <= 0:
        raise ValueError(f"--workers must be positive, got {args.workers}")
    start = time.perf_counter()
    eval_cli = _eval_module()
    ds = CityscapesDataset(root=args.data_dir, split=args.split)
    explicit = eval_cli.load_subset_indices(args.subset_indices)
    indices = eval_cli.select_subset_indices(len(ds), args.sweep_max_images, explicit)
    conditions = args.sweep_conditions or list(SWEEP_CONDITIONS)
    severities = args.sweep_severities or list(SWEEP_SEVERITIES)

    check_or_write_cache_meta(
        args.cache_dir,
        {"sweep_seed": args.sweep_seed, "split": args.split, "num_total": len(ds)},
    )
    jobs = [
        (idx, cond, sev, args.sweep_seed, str(args.cache_dir), args.overwrite)
        for cond in conditions
        for sev in severities
        for idx in indices
    ]
    written = 0
    if args.workers == 1:
        _init_worker(str(args.data_dir), args.split)
        for job in jobs:
            written += int(_cache_one(job))
    else:
        with ProcessPoolExecutor(
            max_workers=args.workers,
            initializer=_init_worker,
            initargs=(str(args.data_dir), args.split),
        ) as pool:
            for did_write in pool.map(_cache_one, jobs, chunksize=4):
                written += int(did_write)
    elapsed = time.perf_counter() - start
    print(
        f"Sweep cache {args.cache_dir}: {len(jobs)} entries for {len(indices)} images x "
        f"{len(conditions)} conditions x {len(severities)} severities; wrote {written}, "
        f"kept {len(jobs) - written}; {elapsed:.1f}s with {args.workers} workers"
    )


if __name__ == "__main__":
    main()
