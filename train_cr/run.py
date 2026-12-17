"""CR-Clean first-principles pure self-play RL runner."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import gc
import json
import os
from pathlib import Path
import signal
import time

import numpy as np

from . import checkpoint as cp
from .config import DEFAULT_PROFILE, PROFILES, make_cfg
from .health import Health, chip_stats, clean, opening, verify


def _user_path(text: str) -> Path:
    return Path(text).expanduser()


def options(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--profile", choices=(*PROFILES, "cpu_smoke"), default=DEFAULT_PROFILE)
    p.add_argument("--deck-pool", choices=("core80", "full900", "mixed900"), default="core80")
    p.add_argument("--sharp-frac", type=float, default=0.0)
    p.add_argument("--adaptive-decks", action="store_true")
    p.add_argument("--inject-exploiter", action="append", type=Path, default=[])
    p.add_argument("--exploiter-target", type=Path)
    p.add_argument("--exploiter-from-ckpt", type=Path)
    p.add_argument("--init-from", type=_user_path, metavar="TRAIN_BUNDLE_NPZ",
                   help="warm start from a cr_clean_train_bundle_v1 archive (actor + aux heads + critic)")
    p.add_argument("--init-opt", type=_user_path, metavar="TRAIN_OPT_NPZ",
                   help="with --init-from: also restore the matching AdamW/PPG optimizer state")
    p.add_argument("--init-reset-clock", action="store_true",
                   help="with --init-from: restart the schedule at update 0 / frame 0")
    p.add_argument("--init-pool-actor", action="append", type=_user_path, default=[], metavar="ACTOR_NPZ",
                   help="extra pure actor archive for the initial league (repeatable, new runs only)")
    p.add_argument("--exploiter-from-bundle", action="store_true",
                   help="with --init-from: train an exploiter whose opponents stay frozen at the bundle policy")
    p.add_argument("--cpu-test", action="store_true", help="Use E=4, T=4, K=2 and FP32 unless overridden")
    p.add_argument("--cpu-serial", action="store_true", help="One optimizer copy, scan four logical chips")
    p.add_argument("--warmup-wait", action="store_true", help="Test only: advance past opening banner")
    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    p.add_argument("--critic-layers", type=int, choices=(2, 3), default=2)
    p.add_argument("--critic-epochs", type=int, choices=(1, 2), default=1)
    p.add_argument("--envs-per-chip", type=int)
    p.add_argument("--ticks", type=int)
    p.add_argument("--macro-ticks", type=int)
    p.add_argument("--workers", type=int)
    p.add_argument("--seed", type=int, default=642)
    p.add_argument("--ghost", type=int, choices=(20, 60, 80, 120), default=60)
    p.add_argument("--history-every", type=int, default=50)
    p.add_argument("--ppg-every", type=int)
    p.add_argument("--lr-scale", type=float, default=1.0)
    p.add_argument("--total-frames", type=int, default=6_000_000_000)
    p.add_argument("--updates", "--max-updates", dest="updates", type=int)
    p.add_argument("--checkpoint-every", type=int, default=100)
    p.add_argument("--export-every", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--end-epoch", type=int)
    p.add_argument("--gcs-prefix")
    p.add_argument("--restore-remote", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--export", type=Path)
    a = p.parse_args(argv)
    for field, small, full in (("envs_per_chip", 4, 128), ("ticks", 4, 128), ("macro_ticks", 2, 16),
                               ("workers", 1, 52), ("bf16", False, True)):
        if getattr(a, field) is None:
            setattr(a, field, small if a.cpu_test else full)
    if a.cpu_test and a.updates is None:
        a.updates = 2
    if not a.cpu_test and (a.cpu_serial or a.warmup_wait or a.profile == "cpu_smoke"):
        p.error("CPU fixtures require --cpu-test")
    if a.cpu_test and (a.gcs_prefix or a.restore_remote or a.envs_per_chip > 4 or a.workers > 6):
        p.error("local run must fit the local resource envelope")
    if a.profile == "cpu_smoke" and (a.export or a.export_every):
        p.error("narrow test network is not a deployment model")
    if a.restore_remote and not (a.resume and a.gcs_prefix):
        p.error("remote restore requires --resume and --gcs-prefix")
    if a.exploiter_from_ckpt and (a.resume or a.exploiter_target):
        p.error("--exploiter-from-ckpt cannot be combined with --resume or --exploiter-target")
    if a.init_from and (a.resume or a.exploiter_target or a.exploiter_from_ckpt):
        p.error("--init-from starts a new run: it cannot be combined with --resume, --exploiter-target "
                "or --exploiter-from-ckpt (use --init-from BUNDLE --exploiter-from-bundle for an exploiter)")
    if not a.init_from and (a.init_opt or a.init_reset_clock or a.exploiter_from_bundle):
        p.error("--init-opt, --init-reset-clock and --exploiter-from-bundle require --init-from")
    if a.init_pool_actor and a.resume:
        p.error("--init-pool-actor only seeds a new run; a resumed run restores its own league")
    if (min(a.workers, a.envs_per_chip, a.macro_ticks, a.ticks, a.checkpoint_every, a.total_frames, a.history_every) < 1
            or a.export_every < 0 or a.envs_per_chip % 4 or a.ticks % a.macro_ticks or a.macro_ticks % 2
            or a.seed < 0 or a.lr_scale <= 0 or (a.updates is not None and a.updates <= 0)):
        p.error("invalid schedule or paired geometry")
    return a


def configuration(a, cfg) -> dict:
    fields = ("deck_pool", "sharp_frac", "adaptive_decks", "envs_per_chip", "ticks", "macro_ticks",
              "workers", "seed", "ghost", "bf16", "critic_epochs", "history_every", "ppg_every",
              "lr_scale", "total_frames", "cpu_test", "cpu_serial", "warmup_wait", "checkpoint_every")
    return dict(model=asdict(cfg), **{k: getattr(a, k) for k in fields})


def report(**record):
    print(json.dumps(clean(record), ensure_ascii=False, allow_nan=False), flush=True)


def _warm_start(a, cfg, learner, league, tables):
    """Learner state from a train bundle (and optionally its optimizer state); returns (state, actor_sha256)."""
    from .bundle import load_opt_bundle, load_train_bundle
    from .learner import _seed

    actor, critic, _, doc = load_train_bundle(a.init_from, tables, profile=cfg.name,
                                              critic_layers=a.critic_layers)
    opt = load_opt_bundle(a.init_opt, doc)[0] if a.init_opt else None
    update, frames = (0, 0) if a.init_reset_clock else (int(doc["update"]), int(doc["frames"]))
    rng = int(a.seed)
    if a.exploiter_from_bundle:
        rng = int(np.random.SeedSequence([a.seed, update, 0x4558]).generate_state(1, dtype=np.uint64)[0])

    def fresh(p):
        zeros = {k: np.zeros_like(v) for k, v in p.items()}
        return dict(m=zeros, v={k: np.zeros_like(v) for k, v in p.items()}, t=np.int32(0))

    host = dict(
        actor=dict(p=actor, **(opt["actor"] if opt else fresh(actor))),
        critic=dict(p=critic, **(opt["critic"] if opt else fresh(critic))),
        ppg_opt=dict(opt["ppg"]) if opt else fresh(actor),
        rng=rng, critic_rng=_seed(rng, 20), update=update, frames=frames,
        rollbacks=dict(ppo=0, ppg=0, critic=0, nonfinite=0),
    )
    state = learner.from_host(host)
    league.update, league.frames = update, frames
    oid = league.register(actor, update, kind="history", milestone=True)
    report(event="init_from", bundle=a.init_from.name, npz_sha256=doc["npz_sha256"],
           actor_sha256=doc["actor_sha256"], critic_sha256=doc["critic_sha256"],
           source_update=doc["update"], source_frames=doc["frames"], update=update, frames=frames,
           optimizer=("restored" if opt else "fresh"),
           steps=[int(np.asarray(host[k]["t"])) for k in ("actor", "critic", "ppg_opt")],
           exploiter=bool(a.exploiter_from_bundle), anchor_oid=oid, schedule=state["schedule"])
    return state, doc["actor_sha256"]


def _seed_pool(paths, template, league, tables, *, skip_sha=None):
    """Register extra pure actors as initial league opponents (auxiliary heads zero-filled)."""
    from .export import load_actor

    for path in paths:
        pure, _, doc = load_actor(path, tables)
        if skip_sha is not None and doc["actor_sha256"] == skip_sha:
            report(event="pool_actor_skipped", path=path.name, reason="same policy as --init-from")
            continue
        full = {k: np.zeros_like(v, dtype=np.float32) for k, v in template.items()}
        for k, v in pure.items():
            if k not in full or full[k].shape != np.shape(v):
                raise ValueError(f"incompatible pool actor key {k} in {path}")
            full[k] = np.asarray(v, dtype=np.float32)
        oid = league.register(full, int(doc.get("update", 0)), kind="history")
        report(event="pool_actor", path=path.name, oid=oid, actor_sha256=doc["actor_sha256"],
               update=int(doc.get("update", 0)), pool_size=len(league.pool))


def train(a):
    if a.cpu_test:
        flags = "--xla_force_host_platform_device_count=4 --xla_cpu_multi_thread_eigen=false"
        if (os.environ.get("CUDA_VISIBLE_DEVICES") != "" or os.environ.get("JAX_PLATFORMS") != "cpu"
                or os.environ.get("XLA_FLAGS") != flags):
            raise RuntimeError("use scripts/cpu_launch.py to launch CPU tests")
    import jax
    from sim.crsim_vecenv_v2 import CrSimV2TablesHandle
    from .collect import Collector
    from .collect_rng import RNG_VERSION
    from .critic import init_critic
    from .decks_v2 import ASSET_SHA256
    from .export import export_actor, load_actor
    from .gae import TerminalReplay, prepare_targets
    from .league import League
    from .learner import Learner
    from .model import init_actor

    start = time.monotonic()
    cfg = make_cfg(a.profile, crit_layers=a.critic_layers)
    config = configuration(a, cfg)
    devices = jax.local_devices()
    backend = jax.default_backend()
    if len(devices) != 4 or backend != ("cpu" if a.cpu_test else "tpu"):
        raise RuntimeError("expected exactly four local devices on selected backend")
    if a.end_epoch is not None and time.time() >= a.end_epoch:
        raise RuntimeError("deadline already reached")

    health = Health(a.run_dir)
    root = a.run_dir / "checkpoints"
    stop = []

    def interrupt(signum, frame):
        stop.append(signum)

    with ExitStack() as stack:
        for sig in (signal.SIGTERM, signal.SIGINT):
            prev = signal.signal(sig, interrupt)
            stack.callback(signal.signal, sig, prev)
        replica = cp.Replica(root, a.gcs_prefix) if a.gcs_prefix else None
        if replica:
            stack.callback(replica.close)
        if a.restore_remote:
            if (root / "latest.json").exists():
                raise FileExistsError("remote restore needs an empty local snapshot directory")
            replica.restore()
        tables = stack.enter_context(CrSimV2TablesHandle())
        hashes = dict(tables.hashes_v4(), inventory_sha256=ASSET_SHA256)
        static = tables.static_tables_v4()[0]
        learner = Learner(cfg, static, macro_ticks=a.macro_ticks, total_frames=a.total_frames,
                          critic_epochs=a.critic_epochs, use_bf16=a.bf16, ppg_every=a.ppg_every,
                          cpu_serial=a.cpu_serial, lr_scale=a.lr_scale)
        league = League(a.seed, a.envs_per_chip, deck_pool=a.deck_pool, history_every=a.history_every,
                        sharp_frac=a.sharp_frac, adaptive_decks=a.adaptive_decks,
                        exploiter_mode=bool(a.exploiter_target or a.exploiter_from_ckpt or a.exploiter_from_bundle))
        replay = TerminalReplay(capacity=512 if a.cpu_test else 32768, per_episode=2, seed=a.seed)
        clocks = (0, 0)
        bundle_sha = None

        if a.resume:
            tree, saved = cp.load(root, hashes=hashes, config=config, mapped=(os.name != "nt"))
            state = learner.from_host(tree["learner"])
            league.load_state_dict(tree["league"])
            replay.load_state_dict(tree["replay"])
            col = tree["collector"]
            if (col["rng_version"] != RNG_VERSION or col["seed"] != a.seed or
                    league.update != state["update"] or state["update"] != saved["update"]
                    or league.frames != state["frames"]):
                raise ValueError("inconsistent snapshot clocks")
            clocks = col["clocks"]
            report(event="resumed", update=state["update"], snapshot=saved["key"],
                   rejected=saved["rejected"], clocks=clocks, replay_size=len(replay),
                   next_pair_id=league.next_pair_id,
                   steps=[int(np.asarray(tree["learner"][k]["t"])) for k in ("actor", "critic", "ppg_opt")],
                   rng=state["rng"], restart="new-games")
            del tree
        else:
            if (root / "latest.json").exists() or (a.run_dir / "train.jsonl").exists():
                raise FileExistsError("existing run, select --resume or a new directory")
            if a.init_from:
                state, bundle_sha = _warm_start(a, cfg, learner, league, tables)
            elif a.exploiter_from_ckpt:
                tree, saved = cp.load(a.exploiter_from_ckpt, hashes=hashes, mapped=False)
                state = learner.from_host(tree["learner"])
                replay.load_state_dict(tree["replay"])
                ex_rng = int(np.random.SeedSequence(
                    [a.seed, int(state["update"]), 0x4558]
                ).generate_state(1, dtype=np.uint64)[0])
                state = dict(state, rng=ex_rng)
                tgt_actor = learner.export_weights(state)
                league.update = int(state["update"])
                league.frames = int(state["frames"])
                league.register(tgt_actor, int(state["update"]), kind="history")
                report(event="exploiter_warm_init", source=str(a.exploiter_from_ckpt),
                       target_update=int(state["update"]), frames=int(state["frames"]),
                       snapshot=saved["key"], replay_size=len(replay))
                del tree, tgt_actor
            else:
                actor_rng, critic_rng = np.random.SeedSequence(a.seed).spawn(2)
                actor = init_actor(cfg, np.random.default_rng(actor_rng))
                critic = init_critic(cfg, np.random.default_rng(critic_rng))
                if a.exploiter_target:
                    tgt, _, doc = load_actor(a.exploiter_target, tables)
                    for k, v in tgt.items():
                        actor[k] = np.asarray(v, np.float32)
                    league.register(actor, int(doc.get("update", 0)), kind="history")
                    report(event="exploiter_init", target=str(a.exploiter_target),
                           target_update=int(doc.get("update", 0)), target_sha=doc["actor_sha256"])
                else:
                    league.register(actor, 0)
                state = learner.init(actor, critic, seed=a.seed)
                del actor, critic

        if a.init_pool_actor:
            _seed_pool(a.init_pool_actor, learner.export_weights(state), league, tables, skip_sha=bundle_sha)

        if a.inject_exploiter:
            template = learner.export_weights(state)
            for ex_path in a.inject_exploiter:
                ex_pure, _, ex_doc = load_actor(ex_path, tables)
                ex_full = {k: np.zeros_like(v, dtype=np.float32) for k, v in template.items()}
                for k, v in ex_pure.items():
                    if k not in ex_full or ex_full[k].shape != np.asarray(v).shape:
                        raise ValueError(f"incompatible injected actor key {k}")
                    ex_full[k] = np.asarray(v, dtype=np.float32)
                ex_oid = league.register(ex_full, update=int(ex_doc.get("update", state["update"])), kind="exploiter")
                report(event="exploiter_injected", path=str(ex_path), oid=ex_oid,
                       actor_sha256=ex_doc["actor_sha256"], pool_size=len(league.pool))

        cp.atomic(a.run_dir / "config.json", cp.canonical(dict(config=config, hashes=hashes)))
        collector = stack.enter_context(Collector(
            cfg, league, tables=tables, seed=a.seed, workers=a.workers,
            ghost_ticks=a.ghost, k=a.macro_ticks, use_bf16=a.bf16,
            clocks=clocks, sequential=a.cpu_serial,
        ))
        if a.warmup_wait:
            collector.warmup_wait()
        before_compile = time.monotonic()
        collector.precompile()
        report(event="ready", profile=cfg.name, deck_pool=a.deck_pool, backend=backend,
               clocks=collector.clocks, config=config, init_s=before_compile - start,
               wire_compile_s=time.monotonic() - before_compile,
               collector=collector.metrics, next_pair_id=league.next_pair_id)

        last = state["update"] + a.updates if a.updates else None
        while state["frames"] < a.total_frames and (last is None or state["update"] < last):
            if stop or (a.end_epoch and time.time() >= a.end_epoch):
                break
            t0 = time.monotonic()
            update = state["update"]
            roll = collector.rollout(state, a.ticks)
            t1 = time.monotonic()
            acts = opening(roll)
            actor_batch, critic_batch, targets = prepare_targets(
                roll, replay,
                seed=np.random.SeedSequence([a.seed, update, 0x5245]),
                critic_k=a.macro_ticks // 2,
                need_aux=learner.need_aux(state),
            )
            del roll
            if a.cpu_test:
                report(event="batch", update=update + 1, targets=targets, actions=acts)
            t2 = time.monotonic()
            state, metrics = learner.update(state, actor_batch, critic_batch)
            del actor_batch, critic_batch
            jax.block_until_ready((state["actor"], state["critic"], state["ppg_opt"]))
            t3 = time.monotonic()
            u = state["update"]
            rotate = u % league.history_every == 0
            league.commit(learner.export_weights(state) if rotate else None, u, state["frames"])
            ending = bool(stop or (a.end_epoch and time.time() >= a.end_epoch)
                          or state["frames"] >= a.total_frames or last == u)
            # Evaluate hard gate BEFORE committing checkpoint / GCS upload / actor export
            pre_row = dict(
                update=u, backend=backend, profile=cfg.name, frames=state["frames"],
                wall_s=t3 - t0, rollout_s=t1 - t0, target_s=t2 - t1, update_s=t3 - t2,
                commit_s=0.0, chip_memory=chip_stats(devices), targets=targets,
                actions=acts, learn=metrics, collector=dict(collector.metrics),
                league=league.metrics(), checkpoint=None,
            )
            gate_check = health.preview(pre_row)
            if gate_check["failures"]:
                health.record(pre_row)
                raise RuntimeError(f"hard gate failed {gate_check['failures']}")
            save_now = ending or u % a.checkpoint_every == 0
            pointer = None
            if save_now:
                bundle = dict(learner=learner.to_host(state), league=league.state_dict(),
                              replay=replay.state_dict(), collector=collector.state_dict())
                summary = clean(dict(
                    clocks=bundle["collector"], frames=state["frames"], rng=state["rng"],
                    replay_size=len(replay),
                    optimizer_steps=[int(np.asarray(bundle["learner"][k]["t"]))
                                     for k in ("actor", "critic", "ppg_opt")],
                ))
                pointer = cp.save(root, bundle, update=u, hashes=hashes, config=config, summary=summary)
                del bundle
                if a.cpu_test:
                    gc.collect()
            t4 = time.monotonic()
            pre_row.update(wall_s=t4 - t0, commit_s=t4 - t3, checkpoint=pointer)
            row = health.record(pre_row)
            report(event="committed", update=u, window=row["window"], learn=metrics,
                   targets=targets, clocks=collector.clocks, checkpoint=pointer)
            if pointer and replica:
                replica.submit(pointer, row)
            if a.export_every > 0 and u % a.export_every == 0:
                actor_path = a.run_dir / "pure_actor" / f"actor_u{u:06d}.npz"
                doc = export_actor(actor_path, learner.export_weights(state), tables,
                                   profile=cfg.name, update=u, ghost_horizon=a.ghost)
                report(event="export_periodic", update=u, path=str(actor_path),
                       npz_sha256=doc["npz_sha256"], actor_sha256=doc["actor_sha256"])
                if replica:
                    replica.submit_actor(actor_path, actor_path.with_suffix(".json"))
            if ending:
                break

        if a.export:
            doc = export_actor(a.export, learner.export_weights(state), tables,
                               profile=cfg.name, update=state["update"], ghost_horizon=a.ghost)
            report(event="export", path=str(a.export), manifest=doc)
            if replica and a.export_every > 0 and state["update"] % a.export_every != 0:
                u_end = state["update"]
                actor_path = a.run_dir / "pure_actor" / f"actor_u{u_end:06d}.npz"
                doc_end = export_actor(actor_path, learner.export_weights(state), tables,
                                       profile=cfg.name, update=u_end, ghost_horizon=a.ghost)
                report(event="export_periodic", update=u_end, path=str(actor_path),
                       npz_sha256=doc_end["npz_sha256"], actor_sha256=doc_end["actor_sha256"])
                replica.submit_actor(actor_path, actor_path.with_suffix(".json"))
        report(event="complete", update=state["update"], frames=state["frames"],
               seconds=time.monotonic() - start, signal=stop)


def main(argv=None):
    a = options(argv)
    if a.verify:
        result = verify(a.run_dir)
        _, snapshot = cp.load(a.run_dir / "checkpoints", verify_only=True)
        report(health=result, update=snapshot["update"], sha256=snapshot["key"], rejected=snapshot["rejected"])
        if result["failures"] or snapshot["rejected"]:
            raise SystemExit(1)
    else:
        train(a)


if __name__ == "__main__":
    main()
