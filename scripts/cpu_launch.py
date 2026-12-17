"""Run a command under the pinned CPU-only JAX environment that ``train_cr --cpu-test`` requires.

It emulates the four TPU chips with four XLA host devices, hides every GPU and pins
BLAS/OpenMP to one thread so CPU runs are deterministic and reproducible.

Examples::

    python scripts/cpu_launch.py -- -m unittest discover -s train_cr/tests -v
    python scripts/cpu_launch.py -- -m train_cr.run --run-dir runs/smoke --profile cpu_smoke \
        --cpu-test --warmup-wait --ticks 4 --macro-ticks 2 --updates 2
    python scripts/cpu_launch.py --cores 0,1,2,3 --log runs/test.log -- -m unittest ...

Everything after ``--`` is passed to the current Python interpreter.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
XLA_FLAGS = "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false"


def cpu_env() -> dict:
    return dict(os.environ, CUDA_VISIBLE_DEVICES="", JAX_PLATFORMS="cpu", XLA_FLAGS=XLA_FLAGS,
                OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
                TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1", NUMEXPR_NUM_THREADS="1",
                PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cores", help="optional CPU affinity list such as 0,1,2,3 (needs psutil)")
    parser.add_argument("--log", type=Path, help="write combined stdout/stderr here instead of the console")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = list(args.command)
    if command[:1] == ["--"]:
        command.pop(0)
    if not command:
        parser.error("provide a Python command after --")
    if args.cores:
        import psutil
        psutil.Process().cpu_affinity(list(map(int, args.cores.split(","))))
    argv = [sys.executable, "-B", "-u", *command]
    started = time.time()
    if args.log:
        args.log.parent.mkdir(parents=True, exist_ok=True)
        with args.log.open("wb") as out:
            rc = subprocess.call(argv, cwd=REPO, env=cpu_env(), stdout=out, stderr=subprocess.STDOUT)
    else:
        rc = subprocess.call(argv, cwd=REPO, env=cpu_env())
    print(json.dumps(dict(argv=command, rc=rc, seconds=round(time.time() - started, 1))), flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
