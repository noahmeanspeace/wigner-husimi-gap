from collections import Counter
import csv
from decimal import Decimal
import json
from pathlib import Path

from scripts.reconcile import reconciled_rows


def test_all_alarm_certificates_match_raw_states_and_report():
    root = Path(__file__).resolve().parents[1]/"results"
    rows = list(reconciled_rows(root))
    signals = json.loads((root/"hunt/scan1/signals.json").read_bytes())
    references = Counter(Path(s["state"]).stem for s in signals)
    assert {r["sha256"]:r["alarm_count"] for r in rows} == dict(references)
    with (root/"candidate_intervals.csv").open(encoding="utf-8", newline="") as f:
        archived = list(csv.DictReader(f))
    assert archived == [{k:str(v) for k,v in row.items()} for row in rows]
    assert len(rows) == 6 and sum(references.values()) == 110
    for row in rows:
        assert 0 < row["G_low"] <= row["G_high"]
        assert row["numeric_working_digits"] >= 50
        assert row["G_low"] <= Decimal(row["G_direct"]) <= row["G_high"]


def test_vacuum_is_a_counterexample_to_clipped_sign_test():
    import math
    from src.baseline import squeezed_integrals
    radius = 4
    clipped = 8*math.pi*((1-math.exp(-radius**2/4))**2 - (1-math.exp(-radius**2)))
    assert -.913 < clipped < -.911
    assert abs(squeezed_integrals(0)["G"]) < 1e-13
