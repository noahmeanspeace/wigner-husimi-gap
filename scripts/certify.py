"""Certify a decimal Fock vector read from a JSON file or standard input."""

import argparse
from collections import Counter
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.rigorous_verify import _state, certify


def _write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with NamedTemporaryFile("w", dir=path.parent, delete=False,
                                encoding="utf-8", newline="\n") as temp:
            name = Path(temp.name)
            json.dump(data, temp, indent=2, ensure_ascii=False, allow_nan=False)
            temp.write("\n")
        name.replace(path)
    finally:
        if name is not None:
            name.unlink(missing_ok=True)


def _ray_key(state):
    values, _ = _state(state)
    a, b = next((a, b) for a, b in values if a or b)
    den = a*a+b*b
    return tuple(((u*a+v*b)/den, (v*a-u*b)/den) for u,v in values)


def _batch(path, dest, options, refine_positive):
    raw = path.read_bytes()
    rows = json.loads(raw)
    by_ray, paths, source_hashes = {}, {}, {}
    status_file = path.with_name("status.json")
    status = json.loads(status_file.read_bytes()) if status_file.exists() else {}
    for row in rows:
        name = row["state"]
        if name not in paths:
            blob = (path.parent/name).read_bytes()
            state = json.loads(blob)
            sha = hashlib.sha256(blob).hexdigest()
            source_hashes[name] = sha
            key = _ray_key(state)
            paths[name] = key
            if key not in by_ray:
                by_ray[key] = dict(state=state, sha=sha,
                                   source=name, aliases=[], events=[])
            by_ray[key]["aliases"].append(name)
        by_ray[paths[name]]["events"].append(row["id"])
    handoff = None
    queue_path = path.with_name("certification_queue.json")
    if queue_path.is_file() and status.get("complete"):
        queue_bytes = queue_path.read_bytes()
        queue = json.loads(queue_bytes)
        expected = Counter((source_hashes[r["state"]], r["id"]) for r in rows)
        received = Counter((c["file_sha256"], event) for c in queue["candidates"]
                           for event in c["trial_ids"])
        if received != expected:
            raise ValueError("the final search handoff and signals disagree on file hashes or alarm IDs")
        handoff = dict(file=queue_path.name, sha256=hashlib.sha256(queue_bytes).hexdigest(),
                       matched_file_event_pairs=len(rows))
    entries = {}
    geometry_cache = {}
    version = _implementation_hash()
    snapshot = hashlib.sha256(raw).hexdigest()
    index_path = dest/"index.json"
    if index_path.exists():
        previous = json.loads(index_path.read_bytes())
        if previous["signals_sha256"] == snapshot:
            entries.update((e["source"], e) for e in previous["states"]
                           if e.get("implementation_sha256") == version and (dest/e["certificate"]).is_file())
    def publish():
        _write(index_path, {
            "message_to_searcher": "Primary certification follows the raw decimal rays in this signals snapshot. Per-ray files and all alarm IDs are indexed here.",
            "signals_sha256": snapshot, "search_complete": status.get("complete"),
            "search_handoff": handoff,
            "implementation_sha256": version,
            "alarm_rows": len(rows), "distinct_source_paths": len(paths),
            "unique_rays": len(by_ray), "certified": len(entries),
            "sign_counts": dict(Counter(entry["sign"] for entry in entries.values())),
            "states": list(entries.values()),
        })
    if not (dest/"index.json").exists():
        publish()
    for item in by_ray.values():
        file = dest/(Path(item["source"]).stem+".json")
        old = json.loads(file.read_bytes()) if file.exists() else None
        reusable = (old and old.get("input_file_sha256") == item["sha"] and
                    old.get("implementation_sha256") == version)
        if reusable and (old["options"] == options or (not refine_positive and old["sign"] != "unresolved")):
            result = old
        else:
            result = certify(item["state"], _geometry_cache=geometry_cache, **options)
            if _implementation_hash() != version:
                raise ValueError("certifier source changed during integration; restart the batch")
            result["input_file_sha256"] = item["sha"]
            result["implementation_sha256"] = version
            if reusable and Decimal(old["G"][1])-Decimal(old["G"][0]) < Decimal(result["G"][1])-Decimal(result["G"][0]):
                result = old
            _write(file, result)
        entries[item["source"]] = dict(certificate=file.name, source=item["source"], aliases=item["aliases"],
                            input_file_sha256=item["sha"],
                            implementation_sha256=result["implementation_sha256"],
                            certificate_file_sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
                            options=result["options"],
                            alarm_ids=item["events"], G=result["G"], sign=result["sign"],
                            method=result["method"])
        publish()
        print(f"{file.stem[:12]} {result['sign']} {result['G']}", flush=True)
    publish()


def _implementation_hash():
    source = Path(__file__).resolve().parents[1]/"src"/"rigorous_verify.py"
    return hashlib.sha256(source.read_bytes()).hexdigest()


def _check_index(signals, directory):
    snapshot = signals.read_bytes()
    index = json.loads((directory/"index.json").read_bytes())
    version = _implementation_hash()
    if (index.get("implementation_sha256") != version or
            index["signals_sha256"] != hashlib.sha256(snapshot).hexdigest()):
        raise ValueError("source or signal snapshot hash mismatch")
    rows = json.loads(snapshot)
    handoff = index.get("search_handoff")
    if handoff:
        raw_queue = signals.with_name(handoff["file"]).read_bytes()
        if hashlib.sha256(raw_queue).hexdigest() != handoff["sha256"]:
            raise ValueError("search handoff checksum mismatch")
    alarms = {}
    for row in rows:
        alarms.setdefault(row["state"], []).append(row["id"])
    assigned = set()
    distinct_rays = set()
    counts = Counter()
    for entry in index["states"]:
        file = directory/entry["certificate"]
        raw = file.read_bytes()
        cert = json.loads(raw)
        state_raw = (signals.parent/entry["source"]).read_bytes()
        if (cert["coefficients"] != json.loads(state_raw)["coefficients"] or
                hashlib.sha256(state_raw).hexdigest() != cert["input_file_sha256"] or
                hashlib.sha256(raw).hexdigest() != entry["certificate_file_sha256"] or
                cert["implementation_sha256"] != version or
                any(entry[k] != cert[k] for k in ("G", "sign", "method", "options",
                                                  "implementation_sha256", "input_file_sha256"))):
            raise ValueError(f"certificate/index mismatch in {file.name}")
        ray = _ray_key(cert)
        if ray in distinct_rays:
            raise ValueError("two certificates assigned to the same ray")
        distinct_rays.add(ray)
        lo, hi = map(Decimal, cert["G"])
        sign = ("strict_positive" if lo>0 else "strict_negative" if hi<0 else
                "exact_zero" if lo==hi==0 else "unresolved")
        if lo>hi or sign != cert["sign"]:
            raise ValueError(f"endpoint/sign mismatch in {file.name}")
        events = []
        for name in entry["aliases"]:
            if name in assigned or name not in alarms or _ray_key(json.loads((signals.parent/name).read_bytes())) != ray:
                raise ValueError(f"bad ray alias {name}")
            assigned.add(name)
            events.extend(alarms[name])
        if Counter(events) != Counter(entry["alarm_ids"]):
            raise ValueError(f"alarm ID mismatch in {file.name}")
        counts[cert["sign"]] += 1
    if (assigned != set(alarms) or index["alarm_rows"] != len(rows) or
            len(index["states"]) != index["unique_rays"] or sum(counts.values()) != index["certified"] or
            dict(counts) != index["sign_counts"]):
        raise ValueError("incomplete coverage or inconsistent sign counts")
    return dict(implementation_sha256=version, matched=len(index["states"]), alarms=len(rows),
                sign_counts=dict(counts))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", help="UTF-8 JSON file, or - for stdin")
    parser.add_argument("-o", "--output", type=Path, help="write certificate here (default stdout)")
    parser.add_argument("--radius", type=int, help="grid disk radius in coherent-amplitude units")
    parser.add_argument("--rings", type=int, default=48)
    parser.add_argument("--sectors", type=int, default=64)
    parser.add_argument("--dps", type=int, default=55, help="output digits, with internal guard bits")
    parser.add_argument("--method", choices=["auto", "near", "grid"], default="auto")
    parser.add_argument("--signals", action="store_true", help="batch a hunt signals.json into an output directory")
    parser.add_argument("--refine-positive", action="store_true",
                        help="also recompute resolved batch states under new options")
    parser.add_argument("--check-index", action="store_true",
                        help="verify a signals snapshot against all certificates in the output directory")
    args = parser.parse_args()
    if args.output and args.input != "-" and Path(args.input).resolve() == args.output.resolve():
        parser.error("the certificate destination must differ from the state input")
    try:
        options = dict(radius=args.radius, rings=args.rings, sectors=args.sectors,
                       dps=args.dps, method=args.method)
        if args.signals or args.check_index:
            if args.input == "-" or args.output is None:
                parser.error("--signals requires input manifest and -o output directory")
            if args.check_index:
                print(json.dumps(_check_index(Path(args.input), args.output)))
            else:
                _batch(Path(args.input), args.output, options, args.refine_positive)
            return
        raw = sys.stdin.buffer.read() if args.input == "-" else Path(args.input).read_bytes()
        version = _implementation_hash()
        result = certify(json.loads(raw.decode("utf-8-sig")), **options)
        if _implementation_hash() != version:
            raise ValueError("certifier source changed during integration; rerun the input")
        result["input_file_sha256"] = hashlib.sha256(raw).hexdigest()
        result["implementation_sha256"] = version
        if args.output is None:
            print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))
        else:
            _write(args.output, result)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"certify: {exc}\n")


if __name__ == "__main__":
    main()
