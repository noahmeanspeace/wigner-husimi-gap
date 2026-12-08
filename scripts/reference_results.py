"""Generate reference data and exact rational arithmetic witnesses."""
import json
from pathlib import Path

from src.baseline import fock_integrals, squeezed_integrals
from src.qubit import compact_certificate, polar_and_disk, rice_moments


def main():
    root = Path(__file__).resolve().parents[1]/"results"
    def save(name, obj):
        (root/name).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")
    save("baseline.json", {"gaussian": [squeezed_integrals(r) for r in [0, .5, 1., 1.5]],
                           "fock": [fock_integrals(i) for i in [1, 2]]})
    lower, tail = compact_certificate()
    checks = []
    for k in ["0", "1.375", "3", "8"]:
        m, b = rice_moments(k)
        m2, b2 = polar_and_disk(k)
        checks.append(dict(k=k, M=str(m), B=str(b), G=str(m*m-8*m.context.pi*b),
                           M_residual=str(abs(m-m2)), B_residual=str(abs(b-b2))))
    save("qubit_certificate.json", dict(reduced_parameter="lambda=|c0/c1|^2/2",
                                        compact_interval=[0, 4], L_n=list(map(str, lower)),
                                        min_coefficient=str(min(lower)), series_tail_upper=str(tail),
                                        constant_term=str(lower[0]), direct_integrals=checks))


if __name__ == "__main__":
    main()
