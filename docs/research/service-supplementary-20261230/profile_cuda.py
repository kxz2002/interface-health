"""Record process-local CUDA peaks around an existing experiment CLI."""

import json
import runpy
import sys
from pathlib import Path

import torch


def main():
    receipt, entry, *arguments = sys.argv[1:]
    if Path(receipt).exists():
        raise FileExistsError(receipt)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    torch.cuda.reset_peak_memory_stats()
    sys.argv = [entry, *arguments]
    try:
        runpy.run_path(entry, run_name="__main__")
    finally:
        torch.cuda.synchronize()
        with Path(receipt).open("x", encoding="utf-8") as stream:
            json.dump(dict(allocated_bytes=torch.cuda.max_memory_allocated(),
                           reserved_bytes=torch.cuda.max_memory_reserved()), stream)


if __name__ == "__main__":
    main()
