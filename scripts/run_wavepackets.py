"""Grid checks on physical finite-energy cubic and Gaussian-comb states."""
import json
from math import pi, sqrt
from pathlib import Path

from scipy.optimize import minimize

from src.wavepackets import heterodyne_grid, heterodyne_h, wigner_l1


def main():
    rows = []
    for kind, cfg in [
        ("cubic", dict(width=1., gamma=.35)),
        ("comb", dict(width=.46, pairs=2, period=2*sqrt(pi), envelope=3.4, phase=.45))]:
        def get_grid(limit, nx, dq):
            return heterodyne_grid(kind, cfg, limit, nx, dq)
        grid = get_grid(14, 512, .22)
        trials = []
        for start in [(.2, .15), (.55, 1.2)]:
            result = minimize(lambda v: heterodyne_h(grid, *v), start, method="Nelder-Mead",
                              options=dict(maxiter=80, xatol=.001, fatol=3e-7),
                              bounds=[(-1.4, 1.4), (-pi, 2*pi)])
            trials.append(dict(r=float(result.x[0]), theta=float(result.x[1]),
                               evaluations=result.nfev, success=bool(result.success)))
        trials.append(dict(r=0., theta=0., evaluations=1, success=True))
        validation = get_grid(18, 768, .12)
        for trial in trials:
            trial["H"] = heterodyne_h(validation, trial["r"], trial["theta"])
        best = min(trials, key=lambda e: e["H"])
        audits = []
        for limit, nx, dq in [(18, 768, .12), (23, 1280, .075), (28, 1792, .05)]:
            grid = get_grid(limit, nx, dq)
            h = heterodyne_h(grid, best["r"], best["theta"])
            b = wigner_l1(kind, cfg, limit, nx*2, dq/2)
            audits.append(dict(limit=limit, nx=nx, dq=dq, H=h, B=b, G=8*pi*(h*h-b)))
        rows.append(dict(kind=kind, parameters=cfg, best=best, trials=trials, audits=audits))
    dest = Path(__file__).resolve().parents[1]/"results"/"wavepackets.json"
    dest.write_text(json.dumps(rows, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
