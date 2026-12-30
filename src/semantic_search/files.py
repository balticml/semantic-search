"""JSON and JSONL files, and run directories."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


def new_run_dir(root: str | Path, name: str) -> Path:
    """`<root>/<YYYYmmdd-HHMMSS>-<name>/`, created; refuses to reuse an existing directory."""
    run = Path(root) / f"{time.strftime('%Y%m%d-%H%M%S')}-{name}"
    run.mkdir(parents=True, exist_ok=False)
    return run


def write_json(path: str | Path, obj: object) -> None:
    """Indented UTF-8 JSON with LF line ends, creating the parent directory."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
