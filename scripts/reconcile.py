"""Intersect final primary and independently derived bounds on identical coefficient inputs."""
import csv
from decimal import Decimal
from hashlib import sha256
import json
from pathlib import Path


def reconciled_rows(results):
    hunt = results/"hunt"/"scan1"
    primary = results/"certified"/"scan1"
    independent = results/"independent"/"scan1"
    manifest = (hunt/"signals.json").read_bytes()
    signals = json.loads(manifest)
    pidx = json.loads((primary/"index.json").read_bytes())
    iidx = json.loads((independent/"coverage.json").read_bytes())
    queue = json.loads((hunt/"certification_queue.json").read_bytes())["candidates"]
    verifier_hash = sha256((results.parent/"src/rigorous_verify.py").read_bytes()).hexdigest()
    files = {r["state"] for r in signals}
    pi = {r["source"]: r for r in pidx["states"]}
    ii = {r["state"]: r for r in iidx["states"]}
    if (sha256(manifest).hexdigest() != pidx["signals_sha256"] or
            sha256(manifest).hexdigest() != iidx["signal_file_sha256"] or
            files != pi.keys() or files != ii.keys() or
            {Path(name).stem for name in files} != {r["coefficient_sha256"] for r in queue}):
        raise ValueError("alarm coverage or manifest checksum differs")
    for entry in sorted(queue, key=lambda r: r["G"]["wide"]):
        digest = entry["coefficient_sha256"]
        name = "states/"+digest+".json"
        raw = (hunt/name).read_bytes()
        state = json.loads(raw)
        proof = json.loads((primary/pi[name]["certificate"]).read_bytes())
        other = json.loads((independent/ii[name]["independent_file"]).read_bytes())
        body = json.dumps({"coefficients": state["coefficients"]},
                          sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
        if (state["coefficients"] != proof["coefficients"] or sha256(body).hexdigest() != digest
                or sha256(raw).hexdigest() != proof["input_file_sha256"]
                or proof["G"] != pi[name]["G"]
                or proof["implementation_sha256"] != verifier_hash
                or other["coefficient_sha256"] != digest):
            raise ValueError("different physical input in the two certificates")
        lo, hi = map(Decimal, proof["G"])
        ilo, ihi = map(Decimal, [other["G_low"], other["G_high"]])
        left, right = max(lo, ilo), min(hi, ihi)
        if left > right:
            raise ValueError("inconsistent certificates")
        estimate = other["direct_integral"]["runs"][-1]
        yield dict(family=entry["family"], sha256=digest, alarm_count=ii[name]["references"],
                   G_coarse=entry["G"]["coarse"], G_wide=entry["G"]["wide"],
                   numeric_working_digits=estimate["working_digits"], G_direct=estimate["G"],
                   primary_low=lo, primary_high=hi, independent_low=ilo, independent_high=ihi,
                   G_low=left, G_high=right,
                   verdict=("positive" if left > 0 else "negative" if right < 0 else "undetermined"))


def main():
    folder = Path(__file__).resolve().parents[1]/"results"
    rows = list(reconciled_rows(folder))
    with (folder/"candidate_intervals.csv").open("w", encoding="utf-8", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
