"""Run or resume track A. Default action only displays the existing checkpoint."""

import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
from tempfile import TemporaryDirectory
import time
from uuid import uuid4

# Keep each small BLAS multiplication single-threaded on this shared machine.
for variable in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[variable] = "1"
sys.dont_write_bytecode = True

import numpy as np
import scipy
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import structured_hunt as h


def encode(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False)


def atomic(path, payload):
    temporary = path.with_name(f".{path.name}.{uuid4().hex}.tmp")
    try:
        temporary.write_text(encode(payload) + "\n", encoding="utf-8")
        for delay in (.01, .02, .04, .08, .16, .32, .64, 1.28, None):
            try:
                os.replace(temporary, path)
                break
            except PermissionError:
                # A concurrent Windows reader may briefly deny file replacement.
                if delay is None:
                    raise
                time.sleep(delay)
    finally:
        temporary.unlink(missing_ok=True)


def utc():
    return datetime.now(timezone.utc).isoformat()


def computation_config(config):
    """A change to output formatting or read-sharing retries permits replay."""
    config = dict(config)
    sources = dict(config.get("source_sha256", {}))
    if "run_hunt.py" in sources:
        runner_hash = sources.pop("run_hunt.py")
        # Original scan1 checkpoint predates separate hashing of the search schedule.
        if runner_hash == "15bf42e88443396d57b81534a68b8dfb1529369b31bb5b3fb119c19a40e6004d":
            config.setdefault("schedule_sha256",
                              "0e32333ba658c246a60af01fcf3b84e3bc464132cc6fc7b9c2b107f3977d8b6d")
        if "schedule_sha256" not in config:
            sources["run_hunt.py"] = runner_hash
        config["source_sha256"] = sources
    return config


def open_ledger(folder, config):
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "states").mkdir(exist_ok=True)
    db = sqlite3.connect(folder / "checkpoint.sqlite3", timeout=15)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
            db.execute("""CREATE TABLE IF NOT EXISTS trials (
                       id TEXT PRIMARY KEY, data TEXT NOT NULL, audit TEXT)""")
            db.execute("INSERT OR IGNORE INTO meta VALUES ('config', ?)", (encode(config),))
            prior = json.loads(db.execute("SELECT v FROM meta WHERE k='config'").fetchone()[0])
            if computation_config(prior) != computation_config(config):
                raise ValueError("checkpoint configuration differs; select another --name")
    except BaseException:
        db.close()
        raise
    return db


def store_state(folder, vector):
    payload = h.coefficient_record(vector)
    digest = hashlib.sha256(encode(payload).encode("utf-8")).hexdigest()
    relative = f"states/{digest}.json"
    if not (folder / relative).exists():
        atomic(folder / relative, payload)
    return relative


def load_state(folder, relative):
    record = json.loads((folder / relative).read_text(encoding="utf-8"))
    expected = hashlib.sha256(encode(record).encode("utf-8")).hexdigest()
    if Path(relative).stem != expected:
        raise ValueError(f"coefficient hash mismatch for {relative}")
    # evaluation() normalizes once, exactly as it does in the screening pass.
    return np.array([complex(float(x), float(y)) for x, y in record["coefficients"]])


def read_rows(db):
    return [(json.loads(d), json.loads(a) if a else None)
            for d, a in db.execute("SELECT data, audit FROM trials ORDER BY id")]


def report_ranges(rows):
    ranges = {}

    def extend(key, numbers):
        numbers = np.asarray(numbers).ravel()
        if key not in ranges:
            ranges[key] = [float(numbers.min()), float(numbers.max())]
        else:
            ranges[key] = [min(ranges[key][0], float(numbers.min())),
                           max(ranges[key][1], float(numbers.max()))]

    for row in rows:
        for name in ("r", "theta"):
            extend(name, row[name])
        for key, value in row["shape"].items():
            if key in ("weights", "centers"):
                arr = np.array(value)
                extend(f"{key}_real", arr[:, 0])
                extend(f"{key}_imag", arr[:, 1])
                extend(f"{key}_magnitude", np.hypot(arr[:, 0], arr[:, 1]))
            else:
                extend(key, value)
    return ranges


def diagnostics(values):
    pairs = (("mesh", "coarse", "dense"), ("domain", "dense", "wide"),
             ("shift", "wide", "shifted"))
    changes = {}
    for label, a, b in pairs:
        first, second = values[a], values[b]
        changes[label] = dict(delta_G=second["G"]-first["G"],
                              abs_delta_M2=abs(second["M"]**2-first["M"]**2),
                              abs_delta_8piB=8*np.pi*abs(second["B"]-first["B"]))
    return changes


def snapshot(db, folder, config, complete=False):
    rows = read_rows(db)
    board, signals = [], []
    for row, audit in rows:
        slim = {key:row[key] for key in ("id", "family", "r", "theta", "state")}
        slim["coarse_G"] = row["coarse"]["G"]
        slim["G"] = audit["values"]["wide"]["G"] if audit else slim["coarse_G"]
        slim["audited"] = audit is not None
        slim["minimum_observed_G"] = min([slim["coarse_G"]] + (
            [v["G"] for v in audit["values"].values()] if audit else []))
        board.append(slim)
        if slim["minimum_observed_G"] <= config["near"]:
            signals.append(slim)
    by_family = {f:[x for x in board if x["family"] == f] for f in h.FAMILIES}
    distinct = {}
    for item in board:
        prior = distinct.get(item["state"])
        if prior is None or (item["audited"] and not prior["audited"]):
            distinct[item["state"]] = item
    ranked = sorted(distinct.values(), key=lambda x:(x["G"], x["id"]))
    atomic(folder / "leaderboard.json",
           dict(ranked=ranked[:30], by_family={f:[x for x in ranked if x["family"] == f][:5]
                                               for f in h.FAMILIES},
                refined_only=[x for x in ranked if x["audited"]][:30]))
    atomic(folder / "signals.json", sorted(signals, key=lambda x:x["minimum_observed_G"]))
    result = dict(config=config, complete=complete, updated_utc=utc(), evaluations=len(rows),
                  grid_passes=len(rows)+4*sum(a is not None for _, a in rows),
                  audited=sum(a is not None for _, a in rows), signals=len(signals),
                  unique_states=len({r["state"] for r, _ in rows}),
                  count_by_stage=dict(Counter(r["id"].split("/")[0] for r, _ in rows)),
                  count_by_phase=dict(Counter(r["phase"] for r, _ in rows)),
                  count_by_family={f:len(vals) for f, vals in by_family.items()},
                  compute_seconds=sum(r["seconds"]+(a["seconds"] if a else 0.) for r,a in rows),
                  ranges={f:report_ranges([r for r,_ in rows if r["family"] == f])
                          for f in h.FAMILIES})
    atomic(folder / "status.json", result)
    return result


def run(folder, config):
    with closing(open_ledger(folder, config)) as db:
        d, seed = config["dimension"], config["seed"]
        blocks = h.mixing_blocks(d)
        memory = {r["id"]:(r, a) for r,a in read_rows(db)}

        @lru_cache(maxsize=32)
        def base(family, shape_string):
            return h.base_ray(family, d, json.loads(shape_string))

        def audit(row):
            if memory[row["id"]][1] is None:
                start = time.perf_counter()
                c = load_state(folder, row["state"])
                values = h.evaluation(c, blocks, config["step"], audit=True)
                if abs(values["coarse"]["G"] - row["coarse"]["G"]) > 1e-11:
                    raise ArithmeticError(f"reconstruction mismatch for {row['id']}")
                report = dict(values=values, changes=diagnostics(values),
                              seconds=time.perf_counter()-start)
                with db:
                    db.execute("UPDATE trials SET audit=? WHERE id=?",
                               (encode(report), row["id"]))
                memory[row["id"]] = (row, report)
                if min(v["G"] for v in values.values()) <= config["near"]:
                    print(f"CHECK {row['id']} coarse={row['coarse']['G']:.9g} "
                          f"wide={values['wide']['G']:.9g} state={row['state']}", flush=True)
                snapshot(db, folder, config)

        def trial(job, family, shape, r, theta, phase):
            theta = float(theta % np.pi)
            if job in memory:
                row = memory[job][0]
                if (row["shape"], row["r"], row["theta"]) != (shape, r, theta):
                    raise ValueError(f"deterministic replay diverged at {job}")
            else:
                start = time.perf_counter()
                c = h.squeeze(base(family, encode(shape)), r, theta)
                state = store_state(folder, c)
                coarse = h.evaluation(c, blocks, config["step"])["coarse"]
                row = dict(id=job, family=family, shape=shape, r=float(r), theta=theta,
                           phase=phase, state=state, coarse=coarse,
                           seconds=time.perf_counter()-start)
                with db:
                    db.execute("INSERT INTO trials VALUES (?, ?, NULL)", (job, encode(row)))
                memory[job] = row, None
                if coarse["G"] <= config["near"]:
                    print(f"SIGNAL {job} G={coarse['G']:.9g} state={state}", flush=True)
                snapshot(db, folder, config)
            if row["coarse"]["G"] <= config["near"]:
                audit(row)
            return row

        for expanded, count in enumerate((config["inner"], config["outer"])):
            stage = ("inner", "outer")[expanded]
            for family in ("cat2", "orbit", "cat3", "cat4", "sparse", "gkp", "cubic"):
                prefix = f"{stage}/{family}"
                samples = []
                for index in range(count):
                    shape, r, theta = h.sample_shape(family, d, index, expanded, seed)
                    samples.append(trial(f"{prefix}/sample/{index:04d}", family, shape,
                                         r, theta, "sample"))
                # Keep both a dilute minimum and a competing shape if requested.
                seeds = sorted(samples, key=lambda row:(row["coarse"]["G"], row["id"]))
                for rank, origin in enumerate(seeds[:config["starts"]]):
                    audit(origin)
                    local = []
                    rmax = 1.45 if expanded else .85
                    start = np.array([origin["r"]/rmax, origin["theta"]/np.pi])
                    dr = .12 if start[0] < .85 else -.12
                    simplex = np.array([start, start+[dr, .08], start+[dr, -.08]])

                    def objective(point):
                        row = trial(f"{prefix}/local{rank}/{len(local):04d}", family,
                                    origin["shape"], point[0]*rmax, point[1]*np.pi, "local")
                        local.append(row)
                        return row["coarse"]["proxy"]

                    minimize(objective, start, method="Nelder-Mead",
                             bounds=[(0., 1.), (None, None)],
                             options=dict(initial_simplex=simplex, maxfev=config["local_evals"],
                                          xatol=1e-4, fatol=2e-7))
                    audit(min(local, key=lambda row:row["coarse"]["G"]))
                print(f"FINISHED {prefix} total_evaluations={len(memory)}", flush=True)
        result = snapshot(db, folder, config, complete=True)
        print(encode({k:result[k] for k in ("evaluations", "audited", "signals", "compute_seconds")}))


def handoff(folder):
    """Publish a single content-deduplicated input list for both certification routes."""
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    if not status["complete"]:
        raise ValueError("the finite batch is still open")
    uri = (folder / "checkpoint.sqlite3").as_uri() + "?mode=ro"
    with closing(sqlite3.connect(uri, uri=True)) as db:
        rows = read_rows(db)
    if len(rows) != status["evaluations"]:
        raise ValueError("ledger and final status disagree")
    near = status["config"]["near"]
    states = {}
    for row, audit in rows:
        values = audit["values"] if audit else {"coarse": row["coarse"]}
        if min(v["G"] for v in values.values()) > near:
            continue
        if audit is None:
            raise ValueError(f"missing mesh/domain checks for {row['id']}")
        path = row["state"]
        if path not in states:
            load_state(folder, path)
            states[path] = dict(input=(folder/path).relative_to(ROOT).as_posix(),
                                file_sha256=hashlib.sha256((folder/path).read_bytes()).hexdigest(),
                                coefficient_sha256=Path(path).stem, family=row["family"],
                                shape=row["shape"], r=row["r"], theta=row["theta"],
                                G={k:v["G"] for k,v in values.items()}, grid=values,
                                changes=audit["changes"], trial_ids=[])
        states[path]["trial_ids"].append(row["id"])
    signals = sorted(states.values(), key=lambda entry:entry["G"]["wide"])
    count = sum(len(s["trial_ids"]) for s in signals)
    if count != status["signals"]:
        raise ValueError("alert count mismatch")
    queue = dict(schema="structured-hunt-certification-queue/v1",
                 routes=["scripts/certify.py", "scripts/independent_certify.py"],
                 input_paths_relative_to="task3_gagatsos_hunt",
                 state_definition="Normalize the exact decimal Fock vector in ascending n order.",
                 threshold_G=near, repeats_included=count, unique=len(states),
                 wide_negative=sum(s["G"]["wide"] < 0 for s in signals),
                 candidates=signals)
    atomic(folder / "certification_queue.json", queue)
    return queue


def plot_alerts(folder, queue):
    if not queue["candidates"]:
        return
    with TemporaryDirectory(dir=folder) as cache:
        os.environ["MPLCONFIGDIR"] = cache
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        keys = ("coarse", "dense", "wide", "shifted")
        fig, ax = plt.subplots(figsize=(8.2, 4.2), layout="constrained")
        for s in queue["candidates"]:
            label = f"{s['family']}  {s['coefficient_sha256'][:8]}"
            ax.plot(range(4), [s["G"][k] for k in keys], marker="o", ms=4, label=label)
        ax.axhline(0, color="0.4", lw=.8)
        ax.set_yscale("symlog", linthresh=1e-8)
        extrema = np.array([[s["G"][k] for k in keys] for s in queue["candidates"]])
        ax.set_ylim(min(-1e-8, 2.5*extrema.min()), max(1e-8, 2.5*extrema.max()))
        ax.set_ylabel("G (symmetric log scale)")
        ax.set_xticks(range(4), ["Coarse", "Dense", "Expanded", "Shifted"])
        ax.grid(axis="y", alpha=.2)
        ax.legend(loc="center left", bbox_to_anchor=(1, .5), fontsize=8, frameon=False)
        for ext in ("pdf", "png"):
            fig.savefig(folder / f"alert_convergence.{ext}", dpi=180)
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="perform search or replay checkpoint")
    parser.add_argument("--baseline-released", action="store_true")
    parser.add_argument("--handoff", action="store_true", help="export final dual-verifier input list")
    parser.add_argument("--name", default="scan1")
    for name, default in (("seed", 20261129), ("dimension", 24), ("inner", 6), ("outer", 12),
                          ("starts", 1), ("local-evals", 22)):
        parser.add_argument("--"+name, type=int, default=default)
    parser.add_argument("--step", type=float, default=.21)
    parser.add_argument("--near", type=float, default=1e-3)
    args = parser.parse_args()
    if not re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]*", args.name):
        parser.error("invalid run name")
    folder = ROOT / "results" / "hunt" / args.name
    if args.handoff and not args.run:
        queue = handoff(folder)
        plot_alerts(folder, queue)
        print(f"{queue['unique']} unique inputs: {folder / 'certification_queue.json'}")
        return
    if not args.run:
        file = folder / "status.json"
        print(file.read_text(encoding="utf-8") if file.exists() else "No checkpoint")
        return
    if not args.baseline_released:
        parser.error("optimization requires explicit --baseline-released")
    if not (8 <= args.dimension <= 64 and args.seed >= 0 and
            1 <= args.starts <= min(args.inner, args.outer) and args.local_evals >= 3 and
            .035 <= args.step <= .45 and np.isfinite(args.near) and args.near >= 0):
        parser.error("invalid parameter range or budget")
    config = {k:v for k,v in vars(args).items() if k not in ("run", "baseline_released", "handoff", "name")}
    config.update(numpy=np.__version__, scipy=scipy.__version__, python=sys.version.split()[0],
                  schedule_sha256=hashlib.sha256(inspect.getsource(run).encode()).hexdigest(),
                  source_sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in (Path(__file__), Path(h.__file__))})
    run(folder, config)
    plot_alerts(folder, handoff(folder))


if __name__ == "__main__":
    main()
