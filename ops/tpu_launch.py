"""Cloud TPU v5e-4 launcher for the ``train_cr`` self-play trainer.

Every cloud identifier comes from the command line or the environment; nothing is
hard-coded. Proxy variables (HTTPS_PROXY / HTTP_PROXY) are inherited from your shell
and never injected.

    variable            flag          meaning
    CR_GCP_PROJECT      --project     GCP project id
    CR_TPU_ZONE         --zone        TPU zone with v5e capacity, e.g. us-west4-a
    CR_TPU_NAME         --tpu         TPU VM name (default: cr-kata-v2)
    CR_GCS_BUCKET       --bucket      gs:// bucket for checkpoint replicas (optional)
    CR_REMOTE_ROOT      --remote-root working directory on the VM (default: $HOME/cr)

Sub-commands:

    check      build and verify the source bundle offline (no network)
    bundle     write the source bundle to a .tar.gz
    create     create a spot v5e-4 TPU VM
    sync       upload the bundle, build libcrsim_v2.so and (with --bootstrap) the venv
    start      launch training inside tmux; arguments after "--" go to train_cr.run
    status     print health.json and the tail of train.log
    delete     delete the TPU VM

Add ``--dry-run`` to print the gcloud commands instead of executing them.

Example::

    export CR_GCP_PROJECT=my-project CR_TPU_ZONE=us-west4-a CR_GCS_BUCKET=gs://YOUR_BUCKET
    python ops/tpu_launch.py create
    python ops/tpu_launch.py sync --bootstrap
    python ops/tpu_launch.py start --run-id apex18m_s1 -- --deck-pool core80 --updates 4000
    python ops/tpu_launch.py status --run-id apex18m_s1
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

MODULE = "train_cr.run"
ACCELERATOR = "v5litepod-4"
RUNTIME_VERSION = "v2-alpha-tpuv5-lite"
SOURCE_FILES = (
    "train_cr/assets/decks_42.json", "sim/__init__.py", "sim/crsim_vecenv_v2.py",
    "sim/build_capi_v2_linux.sh", "sim/build/tables_17.456.261210.bin",
    "train_v2/__init__.py", "train_v2/schema_v2.py", "train_v2/contracts.py",
    "requirements-train.txt",
)
REMOTE_ENV = """set -euo pipefail
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export JAX_PLATFORMS=tpu XLA_FLAGS=--xla_cpu_multi_thread_eigen=false
export LIBTPU_INIT_ARGS="--xla_tpu_enable_async_collective_fusion=true --xla_tpu_enable_async_collective_fusion_fuse_all_gather=true --xla_tpu_enable_async_collective_fusion_multiple_steps=true --xla_tpu_overlap_compute_collective_tc=true"
export CLOUDSDK_CORE_DISABLE_PROMPTS=1
"""


class LaunchError(RuntimeError):
    pass


def require(condition, reason):
    if not condition:
        raise LaunchError(reason)


# --------------------------------------------------------------------------- bundle
def sources():
    from scripts.isolation_audit import audit
    from train_cr.decks_v2 import deck_manifest

    result = audit(ROOT / "train_cr")
    require(not result["violations"], f"training isolation failure: {result['violations']}")
    inventory = deck_manifest()
    require(len(inventory["classic_core_80"]) == 80 and inventory["train_count"] == 900, "training deck inventory")
    files = [ROOT / name for name in SOURCE_FILES]
    files.extend((ROOT / "train_cr").glob("*.py"))
    for directory in ("sim/include", "sim/src"):
        files.extend(f for f in (ROOT / directory).rglob("*") if f.suffix in {".h", ".hpp", ".cpp", ".inc"})
    blobs = {}
    for path in sorted(files):
        rel = path.relative_to(ROOT).as_posix()
        require(path.is_file() and not path.is_symlink() and re.fullmatch(r"[-a-zA-Z0-9_./]+", rel),
                f"bad source {rel}")
        data = path.read_bytes()
        if path.suffix in {".sh", ".py", ".txt"}:
            data = data.replace(b"\r\n", b"\n")
        blobs[rel] = data
    checksums = "".join(f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in blobs.items()).encode()
    blobs["SOURCES.sha256"] = checksums
    return blobs, hashlib.sha256(checksums).hexdigest()


def bundle(blobs) -> bytes:
    data = io.BytesIO()
    with tarfile.open(fileobj=data, mode="w:gz") as tar:
        for name, content in blobs.items():
            entry = tarfile.TarInfo(name)
            entry.size, entry.mode = len(content), 0o644
            tar.addfile(entry, io.BytesIO(content))
    return data.getvalue()


# --------------------------------------------------------------------------- gcloud
class Cloud:
    def __init__(self, a):
        self.project, self.zone, self.tpu = a.project, a.zone, a.tpu
        self.bucket, self.remote, self.dry = a.bucket, a.remote_root, a.dry_run

    def need(self, *names):
        for n in names:
            v = getattr(self, n)
            require(v and not v.startswith("YOUR_"), f"set --{n} (or its CR_* environment variable, see --help)")

    def base(self, *verb):
        return ["gcloud", "compute", "tpus", "tpu-vm", *verb, self.tpu,
                f"--project={self.project}", f"--zone={self.zone}"]

    def run(self, argv, stdin: bytes | None = None, check=True):
        if self.dry:
            print("$ " + shlex.join(argv) + (f"  < [{len(stdin)} bytes]" if stdin else ""))
            return 0
        return subprocess.run(argv, input=stdin, check=check).returncode

    def ssh(self, script: str, stdin: bytes | None = None, check=True):
        return self.run(self.base("ssh") + ["--command", "bash -c " + shlex.quote(script)], stdin, check)


def sync_script(remote, rev, bootstrap):
    src = f"{remote}/releases/{rev}"
    venv = f"""
python3 -m venv {remote}/.venv
{remote}/.venv/bin/pip install -q --upgrade pip
{remote}/.venv/bin/pip install -q -r "$stage/requirements-train.txt" "jax[tpu]" \\
    -f https://storage.googleapis.com/jax-releases/libtpu_releases.html
""" if bootstrap else f"test -x {remote}/.venv/bin/python"
    return REMOTE_ENV + f"""
mkdir -p {remote}/releases
if test -d {src}; then cat >/dev/null; echo CR_SYNC_REUSED {rev}; exit 0; fi
stage=$(mktemp -d {remote}/releases/stage.XXXXXXXX)
trap 'rm -rf -- "$stage"' EXIT
tar -xzf - -C "$stage"
cd "$stage"
echo '{rev}  SOURCES.sha256' | sha256sum --check --quiet
sha256sum --check --quiet SOURCES.sha256
{venv}
sh sim/build_capi_v2_linux.sh
{remote}/.venv/bin/python -B - <<'PY'
import jax
from sim.crsim_vecenv_v2 import CrSimV2TablesHandle
from train_cr.decks_v2 import deck_manifest
assert jax.default_backend() == 'tpu' and len(jax.local_devices()) == 4, jax.devices()
assert deck_manifest()['train_count'] == 900
with CrSimV2TablesHandle() as h:
    assert h.query_obs_v4()[:3] == (4, 2, 3712)
    print(h.hashes_v4())
PY
mv -T "$stage" {src}
trap - EXIT
echo CR_SYNCED {rev}
"""


def start_script(remote, rev, run_id, argv, bucket):
    src, run = f"{remote}/releases/{rev}", f"{remote}/runs/{run_id}"
    cmd = [f"{remote}/.venv/bin/python", "-B", "-u", "-m", MODULE, "--run-dir", run, *argv]
    if bucket and "--gcs-prefix" not in argv:
        cmd += ["--gcs-prefix", f"{bucket.rstrip('/')}/cr/runs/{run_id}"]
    session = "cr_" + run_id
    return REMOTE_ENV + f"""
test -d {src}
mkdir -p {run} {remote}/jax-cache
if tmux has-session -t ={session} 2>/dev/null; then echo 'trainer already active' >&2; exit 1; fi
cat > {run}/launch.sh <<'CR_LAUNCH'
{REMOTE_ENV}
cd {src}
export JAX_COMPILATION_CACHE_DIR={remote}/jax-cache
echo {rev} >> {run}/revisions
rc=0
{shlex.join(cmd)} >> {run}/train.log 2>&1 || rc=$?
echo "$rc" > {run}/host_exit
CR_LAUNCH
rm -f {run}/host_exit
tmux new-session -d -s {session} "exec bash {run}/launch.sh"
echo CR_STARTED {run_id}
"""


def main(argv=None):
    env = os.environ.get
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--project", default=env("CR_GCP_PROJECT", "YOUR_GCP_PROJECT"))
    p.add_argument("--zone", default=env("CR_TPU_ZONE", "YOUR_TPU_ZONE"))
    p.add_argument("--tpu", default=env("CR_TPU_NAME", "cr-kata-v2"))
    p.add_argument("--bucket", default=env("CR_GCS_BUCKET", ""), help="e.g. gs://YOUR_BUCKET (optional)")
    p.add_argument("--remote-root", default=env("CR_REMOTE_ROOT", "$HOME/cr"))
    p.add_argument("--dry-run", action="store_true")
    sub = p.add_subparsers(dest="action", required=True)
    sub.add_parser("check")
    sub.add_parser("bundle").add_argument("--out", type=Path, required=True)
    c = sub.add_parser("create")
    c.add_argument("--on-demand", action="store_true", help="request on-demand instead of spot capacity")
    sub.add_parser("sync").add_argument("--bootstrap", action="store_true")
    s = sub.add_parser("start")
    s.add_argument("--run-id", required=True)
    s.add_argument("train_args", nargs=argparse.REMAINDER, help="arguments after -- for train_cr.run")
    st = sub.add_parser("status")
    st.add_argument("--run-id", required=True)
    st.add_argument("--tail", type=int, default=5)
    sub.add_parser("delete")
    a = p.parse_args(argv)

    if a.action in ("check", "bundle", "sync"):
        blobs, rev = sources()
        archive = bundle(blobs)
    if a.action == "check":
        with tarfile.open(mode="r:gz", fileobj=io.BytesIO(archive)) as tar:
            require(tar.getnames() == list(blobs) and all(tar.extractfile(k).read() == v for k, v in blobs.items()),
                    "archive verification")
        print(json.dumps(dict(files=len(blobs), sha256=rev, archive_bytes=len(archive), kind="v5e-4",
                              entrypoint=MODULE, remote_actions=0)))
        return
    if a.action == "bundle":
        a.out.write_bytes(archive)
        print(json.dumps(dict(out=str(a.out), files=len(blobs), sha256=rev, archive_bytes=len(archive))))
        return

    cloud = Cloud(a)
    cloud.need("project", "zone")
    if a.bucket:
        require(re.fullmatch(r"gs://(?=[a-z0-9])[a-z0-9._-]{2,221}/?", a.bucket), "--bucket must be a gs:// bucket URL")
    if a.action == "create":
        argv = ["gcloud", "compute", "tpus", "tpu-vm", "create", a.tpu, f"--project={a.project}",
                f"--zone={a.zone}", f"--accelerator-type={ACCELERATOR}", f"--version={RUNTIME_VERSION}"]
        if not a.on_demand:
            argv.append("--spot")
        cloud.run(argv)
    elif a.action == "sync":
        cloud.ssh(sync_script(a.remote_root, rev, a.bootstrap), stdin=archive)
    elif a.action == "start":
        require(re.fullmatch(r"[-a-zA-Z0-9_]{1,64}", a.run_id), "invalid run id")
        train_args = a.train_args[1:] if a.train_args[:1] == ["--"] else a.train_args
        blobs, rev = sources()
        cloud.ssh(start_script(a.remote_root, rev, a.run_id, train_args, a.bucket))
    elif a.action == "status":
        run = f"{a.remote_root}/runs/{a.run_id}"
        cloud.ssh(f"set -e; test -d {run}; cat {run}/health.json 2>/dev/null || true; echo; "
                  f"cat {run}/host_exit 2>/dev/null || true; tail -n {int(a.tail)} {run}/train.log")
    elif a.action == "delete":
        cloud.run(cloud.base("delete") + ["--quiet"])


if __name__ == "__main__":
    main()
