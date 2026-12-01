"""Shared helpers: seeding, results output, timing."""
from __future__ import annotations

import json
import os
import random
import time
import tempfile
from contextlib import contextmanager
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
# QUAISAR_RESULTS_DIR lets the multi-seed runner redirect output without
# overwriting the published results/<project>/ files.
RESULTS = Path(os.environ["QUAISAR_RESULTS_DIR"]) if os.environ.get("QUAISAR_RESULTS_DIR") else ROOT / "results"


def set_seed(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
    except ImportError:
        pass


def write_text_safe(path: Path, text: str, tries: int = 30) -> None:
    """Write via a temp file and atomic rename, retrying while Windows has the
    target locked (antivirus, cloud sync and indexers briefly open new files).
    A crash mid-write can no longer leave a half-written results file either."""
    path = Path(path)
    if tries < 1:
        raise ValueError("tries must be positive")
    for attempt in range(tries):
        tmp = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=path.parent,
                prefix=f".{path.name}.", suffix=".tmp", delete=False,
            ) as stream:
                tmp = Path(stream.name)
                stream.write(text)
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == tries - 1:
                raise
        finally:
            if tmp is not None:
                tmp.unlink(missing_ok=True)
        time.sleep(min(2.0, 0.1 * 2**attempt))


def save_results(project: str, data: dict) -> Path:
    out = RESULTS / project
    out.mkdir(parents=True, exist_ok=True)
    path = out / "results.json"
    write_text_safe(path, json.dumps(data, indent=2, default=float))
    return path


def results_dir(project: str) -> Path:
    out = RESULTS / project
    out.mkdir(parents=True, exist_ok=True)
    return out


@contextmanager
def timer(store: dict, key: str):
    t0 = time.perf_counter()
    yield
    store[key] = round(time.perf_counter() - t0, 3)


def table(rows: list[dict], cols: list[str]) -> str:
    widths = {c: max([len(c), *(len(f"{r.get(c, '')}") for r in rows)]) for c in cols}
    line = "  ".join(c.ljust(widths[c]) for c in cols)
    sep = "  ".join("-" * widths[c] for c in cols)
    body = "\n".join("  ".join(f"{r.get(c, '')}".ljust(widths[c]) for c in cols) for r in rows)
    return f"{line}\n{sep}\n{body}"
