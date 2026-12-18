"""Build the isolated public lookahead engine. Does not replace the match engine."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import os
from pathlib import Path
import subprocess
import sys

SIM = Path(__file__).resolve().parents[1] / "sim"
CORE = ("expr_filter data_tables pathfinding_grid pathfinding_move combat_target "
        "match_deploy projectile_area actions_batch_a actions_batch_b parity_trace "
        "official_replay battle_world public_search").split()


def build(cxx, jobs, rebuild, windows):
    flags = ["-std=c++17", "-march=x86-64-v3", "-O3", "-ffp-contract=off",
             "-fno-semantic-interposition", "-Wall", "-Wextra", "-pthread", "-I", str(SIM / "include")]
    link = ["-shared", "-pthread"]
    build_dir = SIM / "build"
    out = build_dir / ("libcrsearch.dll" if windows else "libcrsearch.so")
    obj = build_dir / ("search_win" if windows else "search_linux")
    obj.mkdir(parents=True, exist_ok=True)
    if windows:
        link += ["-static", "-static-libgcc", "-static-libstdc++"]
    else:
        flags += ["-fPIC"]
        exports = obj / "exports.map"
        exports.write_text("{ global: crsearch_*; local: *; };\n")
        link += ["-Wl,--version-script=" + str(exports), "-Wl,-z,defs"]
    version = subprocess.check_output([cxx, "--version"])
    key = hashlib.sha256(version + repr(flags).encode()).hexdigest()
    records = obj / "compiler.txt"
    fresh = rebuild or not records.exists() or records.read_text() != key
    shared = [Path(__file__), *(SIM / "include/crsim").glob("*.h*")]
    latest = max(p.stat().st_mtime_ns for p in shared)
    private = max([latest, (SIM / "src/sim_capi_v2.cpp").stat().st_mtime_ns] +
                  [p.stat().st_mtime_ns for p in (SIM / "src").glob("*.hpp")])

    def compile_module(name):
        cpp = SIM / "src" / (name + ".cpp")
        target = obj / (name + ".o")
        if fresh or not target.exists() or target.stat().st_mtime_ns < max(
                private if name == "public_search" else latest, cpp.stat().st_mtime_ns):
            print("Compiling", cpp.name, flush=True)
            tmp = target.with_suffix(".new.o")
            subprocess.run([cxx, *flags, "-c", str(cpp), "-o", str(tmp)], check=True)
            os.replace(tmp, target)
        return str(target)

    with ThreadPoolExecutor(max_workers=jobs) as pool:
        objects = list(pool.map(compile_module, CORE))
    records.write_text(key)
    tmp = out.with_suffix(".new" + out.suffix)
    subprocess.run([cxx, *link, *objects, "-o", str(tmp)], check=True)
    os.replace(tmp, out)
    print(hashlib.sha256(out.read_bytes()).hexdigest(), out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cxx", default=os.environ.get("CXX", "g++"))
    p.add_argument("-j", "--jobs", type=int, default=2)
    p.add_argument("--rebuild", action="store_true")
    p.add_argument("--windows", action="store_true", default=sys.platform == "win32")
    args = p.parse_args()
    build(args.cxx, args.jobs, args.rebuild, args.windows)
