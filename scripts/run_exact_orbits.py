"""Physical Gaussian orbit supplement. Launch as python -m scripts.run_exact_orbits."""
import json
from math import pi, sqrt
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from src.gaussian_orbits import normalize_seed, normal_grid, orbit_husimi, wigner_integrals


def seeds():
    yield "single_plus_two", "fock", [1, 2], [1, .5+.3j]
    yield "vacuum_two_four", "fock", [0, 2, 4], [1, .62j, -.4]
    yield "sparse_17_26", "fock", [0, 17, 26], [1, .48+.1j, -.4j]
    yield "article_eq19", "coherent", [0j, complex(3*sqrt(2))], [1, .2]
    yield "cat3", "coherent", list(1.5*np.exp(2j*pi*np.arange(3)/3)), [1, .6j, -.8]
    yield "cat4", "coherent", [1.6+0j, -.8j, -1.6+0j, 1.4j], [1, -.7j, .8, -.6]


def main():
    rows = []
    for name, kind, atoms, raw in seeds():
        weights = normalize_seed(kind, atoms, raw)
        grid = normal_grid(12, .19)
        def objective(params):
            return orbit_husimi(kind, atoms, weights, *params, grid)
        trials = []
        for r0, theta0 in [(.2, .15), (.55, 1.1), (1.1, 2.35)]:
            opt = minimize(objective, [r0, theta0], method="Nelder-Mead",
                           bounds=[(-1.5, 1.5), (-pi, 2*pi)],
                           options=dict(maxiter=100, xatol=1e-4, fatol=1e-7,
                                        initial_simplex=[[r0, theta0], [r0+.13, theta0],
                                                         [r0, theta0+.23]]))
            trials.append(dict(r=float(opt.x[0]), theta=float(opt.x[1]),
                               h=float(opt.fun), nfev=opt.nfev, success=bool(opt.success)))
        candidates = [*trials, dict(r=0., theta=0., h=objective([0, 0]),
                                    nfev=1, success=True)]
        selection_grid = normal_grid(15, .045)
        for entry in candidates:
            entry["validated_h"] = orbit_husimi(
                kind, atoms, weights, entry["r"], entry["theta"], selection_grid)
        best = min(candidates, key=lambda entry: entry["validated_h"])
        records = []
        for step, limit in [(.095, 13), (.045, 15)]:
            b, mass, purity = wigner_integrals(kind, atoms, weights, limit, step)
            audit_grid = normal_grid(limit, step)
            h = orbit_husimi(kind, atoms, weights, best["r"], best["theta"], audit_grid)
            h0 = orbit_husimi(kind, atoms, weights, 0, 0, audit_grid)
            records.append(dict(step=step, limit=limit, B=b, mass=mass, purity=purity,
                                H0=h0, H=h, G0=8*pi*(h0*h0-b), G=8*pi*(h*h-b)))
        rows.append(dict(seed=name, kind=kind, atoms=[[v.real, v.imag] for v in atoms],
                         weights=[[complex(v).real, complex(v).imag] for v in raw],
                         trials=candidates, best=best, audits=records))
    out = Path(__file__).resolve().parents[1]/"results"/"exact_orbits.json"
    out.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
