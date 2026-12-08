"""Read one finite coefficient vector and emit its independent certificate as JSON."""

import argparse
from collections import Counter
from decimal import Decimal, localcontext
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.independent_check import certify, direct_grid, direct_integral, ray_key


def _save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as tmp:
        name = Path(tmp.name)
        try:
            json.dump(value, tmp, indent=2, allow_nan=False)
            tmp.write("\n")
        except BaseException:
            tmp.close()
            name.unlink(missing_ok=True)
            raise
    try:
        name.replace(path)
    finally:
        name.unlink(missing_ok=True)


def _check_state(state, args):
    result = certify(state, args.digits)
    if not args.bounds_only:
        result["direct_integral"] = direct_integral(state, args.dps, args.order)
    return result


def _signals(args):
    manifest_bytes = args.input.read_bytes()
    refs = Counter(r["state"] for r in json.loads(manifest_bytes.decode("utf-8-sig")))
    records = []
    by_ray = {}
    out = args.signals
    root = args.input.parent.resolve()
    for ref, count in sorted(refs.items()):
        source = (root/ref).resolve()
        if not source.is_relative_to(root):
            raise ValueError(f"state reference escapes the scan directory: {ref}")
        state = {"coefficients": json.loads(source.read_bytes())["coefficients"]}
        body = json.dumps(state, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        digest = hashlib.sha256(body).hexdigest()
        if source.stem != digest:
            raise ValueError(f"coefficient hash mismatch: {ref}")
        key = ray_key(state)
        if key in by_ray:
            by_ray[key]["references"] += count
            by_ray[key].setdefault("equivalent_states", []).append(ref)
            continue
        audit = _check_state(state, args)
        rel = "certificates/" + digest + ".json"
        _save(out/rel, {"coefficient_sha256": digest, **audit})
        row = {"state": ref, "references": count, "independent_file": rel,
               "independent_G": [audit["G_low"], audit["G_high"]]}
        if args.with_primary:
            # Keep the second computation in a separate interpreter. Only the
            # coefficient payload crosses its stdin; neither route sees the other's output.
            cli = Path(__file__).with_name("certify.py")
            command = [sys.executable, "-B", str(cli), "-"]
            for grid_args in ([], ["--rings", "384", "--sectors", "512"]):
                run = subprocess.run(command + grid_args, input=body, stdout=subprocess.PIPE, check=True)
                primary = json.loads(run.stdout)
                if primary["sign"] != "unresolved":
                    break
            if primary["coefficients"] != state["coefficients"]:
                raise ValueError("primary certificate coefficient mismatch")
            rel = "primary/" + digest + ".json"
            _save(out/rel, primary)
            left = max(Decimal(audit["G_low"]), Decimal(primary["G"][0]))
            right = min(Decimal(audit["G_high"]), Decimal(primary["G"][1]))
            if left > right:
                raise ArithmeticError(f"disjoint independent and primary certificates for {ref}")
            row.update(primary_file=rel, primary_G=primary["G"], intersection=[str(left), str(right)])
        records.append(row)
        by_ray[key] = row
    index = {"signal_file_sha256": hashlib.sha256(manifest_bytes).hexdigest(),
             "signal_rows": sum(refs.values()), "unique_states": len(records), "states": records}
    _save(out/"coverage.json", index)
    return index


def _grid_errors(runs, limits):
    with localcontext() as arithmetic:
        numbers = [Decimal(s) for s in limits] + [Decimal(r[k]) for r in runs for k in ("H","W_L1","G")]
        # All differences below are exact decimal differences, including the
        # distance to certified endpoints when numbers have unlike exponents.
        arithmetic.prec = max(n.adjusted() for n in numbers)-min(n.as_tuple().exponent for n in numbers)+4
        lo, hi = map(Decimal, limits)
        checks = []
        for i, r in enumerate(runs):
            g = Decimal(r["G"])
            changes = ({k: str(abs(Decimal(r[k])-Decimal(runs[i-1][k]))) for k in ("H","W_L1","G")}
                       if i else {})
            checks.append({
                "radial_order": r["radial_order"], "angle_count": r["angle_count"], "G": r["G"],
                "absolute_changes": changes, "inside": lo <= g <= hi,
                "distance_outside": str(max(lo-g, g-hi, Decimal(0))),
                "estimate_minus_true_G_interval": [str(g-hi), str(g-lo)],
                "absolute_G_error_upper_from_certificate": str(max(abs(g-lo),abs(g-hi))),
            })
        # Numerical stopping test; only the separate primary bracket certifies an error.
        threshold = (hi-lo)/10
        converged = (len(runs) >= 3 and checks[-2]["inside"] and checks[-1]["inside"]
                     and Decimal(checks[-1]["absolute_changes"]["G"]) <= threshold)
        return checks, str(threshold), converged


def _refine_selected(args):
    out = args.signals
    source_dir = args.input.parent
    index = json.loads((out/"coverage.json").read_bytes())
    manifest = args.input.read_bytes()
    manifest_digest = hashlib.sha256(manifest).hexdigest()
    primary_dir = out.parents[1]/"certified"/out.name
    primary_index = json.loads((primary_dir/"index.json").read_bytes())
    if not (index["signal_file_sha256"] == manifest_digest == primary_index["signals_sha256"]):
        raise ValueError("the two archives must cover the same signal snapshot")
    official = {row["source"]: row for row in primary_index["states"]}
    rows = {row["state"]: row for row in index["states"]}
    if set(official) != set(rows) or set(rows) != {r["state"] for r in json.loads(manifest)}:
        raise ValueError("incomplete state coverage in one of the archives")
    selected = set()
    unresolved = []
    if args.compare_audit:
        comparison_raw = args.compare_audit.read_bytes()
        comparison = json.loads(comparison_raw, parse_float=Decimal)
        comparison_rows = {r["coefficient_sha256"]: r for r in comparison["states"]}
    for prefix in args.refine:
        matches = [ref for ref in rows if Path(ref).stem.startswith(prefix)]
        if len(matches) != 1:
            raise ValueError(f"expected one signal state matching {prefix}")
        selected.update(matches)
    for ref, row in rows.items():
        state_raw = (source_dir/ref).read_bytes()
        state = {"coefficients": json.loads(state_raw)["coefficients"]}
        digest = hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()
        primary_path = primary_dir/official[ref]["certificate"]
        primary_raw = primary_path.read_bytes()
        primary = json.loads(primary_raw)
        cert_path = out/row["independent_file"]
        cert = json.loads(cert_path.read_bytes())
        if (digest != Path(ref).stem or digest != cert["coefficient_sha256"]
                or primary["input_file_sha256"] != hashlib.sha256(state_raw).hexdigest()
                or primary["coefficients"] != state["coefficients"] or primary["G"] != official[ref]["G"]):
            raise ValueError(f"mismatched coefficient or primary certificate for {ref}")
        lo = max(Decimal(cert["G_low"]),Decimal(primary["G"][0]))
        hi = min(Decimal(cert["G_high"]),Decimal(primary["G"][1]))
        if hi < lo:
            raise ArithmeticError(f"disjoint certificates for {ref}")
        row.update(primary_file=Path(os.path.relpath(primary_path,out)).as_posix(),
                   coefficient_sha256=digest, primary_certificate_sha256=hashlib.sha256(primary_raw).hexdigest(),
                   primary_G=primary["G"], intersection=[str(lo),str(hi)])
        if ref not in selected:
            continue
        diagnostic = cert["direct_integral"]
        runs = diagnostic["runs"]
        checks, threshold, done = _grid_errors(runs, row["intersection"])
        while not done and runs[-1]["radial_order"]*2 <= args.max_order:
            last = runs[-1]
            order = last["radial_order"]*2
            runs.append(direct_grid(state,order,last["angle_count"]*2,last["working_digits"]))
            checks, threshold, done = _grid_errors(runs, row["intersection"])
        original_checks = [c for c in checks if c["radial_order"] in (20,40)]
        diagnostic["refinement"] = {
            "primary_certificate_sha256": row["primary_certificate_sha256"], "target_G": row["intersection"],
            "criterion": "two successive G inside the intersection, absolute change <= interval width / 10",
            "absolute_change_threshold": threshold, "empirical_convergence_met": done, "levels": checks,
            "original_outside_levels": [c for c in original_checks if not c["inside"]],
        }
        diagnostic["absolute_changes"] = checks[-1]["absolute_changes"]
        diagnostic["all_absolute_changes_below_1e-50"] = all(
            Decimal(v)<Decimal("1e-50") for v in diagnostic["absolute_changes"].values())
        if args.compare_audit:
            other = comparison_rows[digest]
            if other["input_file_sha256"] != primary["input_file_sha256"] or other["primary_G"] != primary["G"]:
                raise ValueError(f"comparison audit state or primary interval mismatch: {ref}")
            levels = []
            with localcontext() as arithmetic:
                arithmetic.prec = runs[-1]["working_digits"] + 32
                for j, sample in enumerate(other["runs"]):
                    g = Decimal(str(sample["G"]))
                    prior = Decimal(str(other["runs"][j-1]["G"])) if j else None
                    levels.append({"radius": sample["radius"], "radial_panels": sample["radial_panels"],
                                   "angle_count": sample["angular_nodes"], "G": str(g), "inside": lo <= g <= hi,
                                   "absolute_G_change": str(abs(g-prior)) if j else None,
                                   "absolute_difference_to_final_independent_G": str(abs(g-Decimal(runs[-1]["G"])))})
            diagnostic["comparison_audit"] = {"method": comparison["method"], "levels": levels,
                "source": Path(os.path.relpath(args.compare_audit,out)).as_posix(),
                "file_sha256": hashlib.sha256(comparison_raw).hexdigest()}
        row["direct_final_order"] = runs[-1]["radial_order"]
        row["direct_convergence_met"] = done
        _save(cert_path,cert)
        if not done:
            unresolved.append(ref)
    _save(out/"coverage.json",index)
    if unresolved:
        raise ArithmeticError(f"grid check unresolved at the requested maximum order: {unresolved}")
    return index


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON with coefficients in ascending Fock order")
    parser.add_argument("--digits", type=int, default=60, help="decimal digits for outward endpoints")
    parser.add_argument("--dps", type=int, default=60, help="first numerical working precision (>=50)")
    parser.add_argument("--order", type=int, default=20, help="first radial order for dense cubature")
    parser.add_argument("--bounds-only", action="store_true", help="skip both numerical passes")
    parser.add_argument("--signals", type=Path, metavar="OUTPUT_DIR",
                        help="input is a hunt signals.json; write per-state certificates and coverage")
    parser.add_argument("--with-primary", action="store_true",
                        help="also run the primary coefficient-only CLI for each signal state")
    parser.add_argument("--refine", nargs="+", metavar="STATE_PREFIX",
                        help="refine only these existing dense checks against the final primary archive")
    parser.add_argument("--max-order", type=int, default=1280, help="highest radial order for --refine")
    parser.add_argument("--compare-audit", type=Path,
                        help="after refinement, compare against this separate direct-audit JSON")
    args = parser.parse_args()
    if args.refine:
        if not args.signals or args.bounds_only:
            parser.error("--refine needs --signals OUTPUT_DIR and numerical integration")
        result = _refine_selected(args)
    elif args.signals:
        result = _signals(args)
    else:
        if args.with_primary:
            parser.error("--with-primary requires --signals")
        with args.input.open(encoding="utf-8-sig") as stream:
            state = {"coefficients": json.load(stream)["coefficients"]}
        result = _check_state(state, args)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
