"""Package a portable Bot with pinned settings, weights, runtime and search libraries."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime.kata_search import SearchConfig
from scripts.fetch_search_weights import digest, fetch


HEADER = '''"""Portable Kata search. Keep this file and the adjacent directories together."""
import hashlib
import importlib
import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
FILES = {files}
for name, expected in FILES.items():
    with (ROOT / name).open("rb") as source:
        checksum = hashlib.sha256()
        for block in iter(lambda: source.read(1 << 20), b""):
            checksum.update(block)
        if checksum.hexdigest() != expected:
            raise RuntimeError("Dependency checksum mismatch for " + name)

'''

TEMPLATE = HEADER + '''# Isolate the package from other bot modules or a pre-existing runtime import.
key = "_kata_" + hashlib.sha256(str(ROOT).encode()).hexdigest()[:24]
spec = importlib.util.spec_from_file_location(key, ROOT / "runtime/__init__.py")
package = importlib.util.module_from_spec(spec)
sys.modules[key] = package
spec.loader.exec_module(package)
search = importlib.import_module(key + ".kata_search")
CONFIG = search.SearchConfig(**{config})
ENGINE = search.SearchEngine(CONFIG, device={device!r}, batch={batch}, sim_workers={workers},
                             graph={graph}, fast_bf16={fast})


class Bot(search.SearchSeat):
    def __init__(self):
        super().__init__(ENGINE)
'''

ADAPTIVE = HEADER + '''# A real importable package is required for multiprocessing spawn.
import torch
sys.path.insert(0, str(ROOT))
search = importlib.import_module("{package}.kata_search")
guard = importlib.import_module("{package}.isolated_search")
DEVICE = {device!r} or ("cuda" if torch.cuda.is_available() else "cpu")
OPTIONS = {config}
OPTIONS["fast_fp16"] = DEVICE == "cuda"
CONFIG = search.SearchConfig(**OPTIONS)
KWARGS = dict(device=DEVICE, sim_workers={workers}, graph={graph}, fast_bf16={fast})

if {isolated}:
    # Instantiate Bot() under if __name__ == "__main__" and close it after use.
    class Bot(guard.IsolatedSeat):
        def __init__(self):
            threads = {threads} or (1 if DEVICE == "cuda" else 4)
            super().__init__(CONFIG, threads=threads, **KWARGS)
else:
    ENGINE = search.SearchEngine(CONFIG, batch={batch}, **KWARGS)

    class Bot(search.SearchSeat):
        def __init__(self):
            super().__init__(ENGINE)
'''


def export(args):
    dest = args.out.resolve()
    if dest.exists():
        raise FileExistsError(f"Use a new destination directory: {dest}")
    workers = args.sim_workers
    if workers is None:
        workers = 2 if args.adaptive and args.batch == 1 else 1
    if args.batch < 1 or not 1 <= workers <= 8:
        raise ValueError("Expected batch >= 1 and 1..8 simulation workers")
    isolated = args.adaptive and not args.shared and args.batch == 1
    if args.threads is not None and (not isolated or args.threads < 1):
        raise ValueError("--threads requires a positive count and an isolated --adaptive bot")
    if args.shared and not args.adaptive:
        raise ValueError("--shared only applies to adaptive mode")
    ms = args.time_ms if args.time_ms is not None else (250. if args.adaptive else 205.)
    config = SearchConfig(evals=None if args.adaptive else args.evals,
                          ticks=args.ticks, replies=args.replies, time_ms=ms,
                          deep=args.deep, q_filter=args.q_filter, fast_fp16=args.fast_fp16,
                          compact_replies=args.compact_replies)
    if args.fast_fp16 and (args.fast_bf16 or args.device == "cpu"):
        raise ValueError("Fast FP16 requires CUDA and no BF16 mode")
    if args.fast_bf16 and args.device == "cuda":
        raise ValueError("Fast BF16 requires CPU")
    target = args.target
    if target == "native":
        target = "windows" if sys.platform == "win32" else "linux"
    files = ["runtime/" + name for name in (
        "__init__.py", "apex18m_torch.py", "apex18m_decision.py",
        "kata_search.py", "public_tree.py", "search_inference.py", "card_vocab_v4.json")]
    files.append("weights/decision.json")
    if args.adaptive:
        files.extend(["runtime/adaptive_search.py", "runtime/isolated_search.py"])
    if config.q_filter:
        files.extend(["runtime/action_value.py", "runtime/action_value.npz"])
    if config.compact_replies:
        files.append("runtime/reply.npz")
    actors = ["enhanced_actor"]
    if config.uses_tree:
        actors += ["actor_u008100", "aux_heads_u008100"]
        files.extend(["sim/build/tables_17.456.261210.bin", "sim/LICENSE-APACHE-2.0", "sim/NOTICE"])
        if target in ("windows", "both"):
            files.append("sim/build/libcrsearch.dll")
        if target in ("linux", "both"):
            files.append("sim/build/libcrsearch.so")
    for actor in actors:
        fetch(ROOT / "weights" / (actor + ".npz"), verify_only=True)
        files.extend("weights/" + actor + ext for ext in (".npz", ".json"))
    missing = [name for name in files if not (ROOT / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Build the target libraries first. Missing {missing}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "package"
        for name in files + ["requirements-eval.txt", "LICENSE"]:
            (stage / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / name, stage / name)
        hashes = {name: digest(stage / name) for name in sorted(files)}
        template, package, device = TEMPLATE, None, args.device
        if args.adaptive:
            template = ADAPTIVE
            package = "_kata_" + hashlib.sha256(repr(hashes).encode()).hexdigest()[:24]
            (stage/"runtime").rename(stage/package)
            hashes = {name.replace("runtime/", package+"/", 1): h for name, h in hashes.items()}
            if args.fast_bf16 or args.fast_fp16:
                device = "cpu" if args.fast_bf16 else "cuda"
        bot = template.format(files=repr(hashes).replace(", ", ",\n         "),
                              config=repr(asdict(config)), device=device,
                              batch=args.batch, workers=workers, threads=args.threads,
                              graph=not args.eager, fast=args.fast_bf16,
                              isolated=isolated, package=package)
        (stage / "bot.py").write_bytes(bot.encode("utf-8"))
        stage.rename(dest)
    print("SHA-256", hashlib.sha256(bot.encode("utf-8")).hexdigest(), dest / "bot.py")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--target", choices=["native", "linux", "windows", "both"], default="native")
    p.add_argument("--device", choices=["cuda", "cpu"], help="Auto-detect CUDA by default")
    p.add_argument("--batch", type=int, default=1, help="Simultaneous games sharing inference")
    p.add_argument("--sim-workers", type=int)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--evals", type=int, default=16)
    modes.add_argument("--adaptive", action="store_true",
                       help="Time-controlled Apex, isolated by default for a single seat")
    p.add_argument("--shared", action="store_true", help="Use adaptive search in the current process")
    p.add_argument("--threads", type=int, help="PyTorch threads in an isolated adaptive worker")
    p.add_argument("--ticks", type=int, default=35)
    p.add_argument("--replies", type=int, default=4)
    p.add_argument("--time-ms", type=float, help="Default 250 for adaptive, 205 for fixed evaluations")
    p.add_argument("--fast-bf16", action="store_true")
    p.add_argument("--fast-fp16", action="store_true", help="Use half precision on CUDA")
    p.add_argument("--deep", action="store_true", help="Use three successive search layers")
    p.add_argument("--q-filter", action="store_true", help="Screen moves with the compact Q model")
    p.add_argument("--compact-replies", action="store_true", help="Use the compact public reply ranker")
    p.add_argument("--eager", action="store_true")
    export(p.parse_args())
