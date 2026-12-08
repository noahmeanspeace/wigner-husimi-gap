from contextlib import closing
import json
from math import factorial, pi, sqrt
from pathlib import Path
import tempfile

import mpmath as mp
import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import eval_hermite
import sympy as sp

from scripts import run_hunt as runner
from src import structured_hunt as h


@pytest.mark.parametrize("family", h.FAMILIES)
def test_families_seeded_and_export_post_squeeze(family):
    args = (family, 14, 2, True, 191)
    shape, r, theta = h.sample_shape(*args)
    assert (shape, r, theta) == h.sample_shape(*args)
    c = h.base_ray(family, 14, shape)
    squeezed = h.squeeze(c, r, theta)
    assert abs(np.vdot(squeezed, squeezed)-1) < 8e-16
    assert np.linalg.norm(squeezed-c) > 1e-4
    assert np.linalg.norm(h.squeeze(squeezed, -r, theta)-c) < 6e-14
    assert np.linalg.norm(h.squeeze(c, r, theta+pi)-squeezed) < 1e-13
    payload = h.coefficient_record(squeezed)
    assert list(payload) == ["coefficients"]
    assert all(type(x) is str for pair in payload["coefficients"] for x in pair)
    assert np.array_equal([complex(float(x), float(y)) for x,y in payload["coefficients"]], squeezed)
    assert abs(abs(np.vdot(h.read_ray(payload), squeezed))-1) < 5e-16


def test_vacuum_grid_and_squeeze_convention():
    c = np.zeros(24)
    c[0] = 1.
    data = h.evaluation(c, h.mixing_blocks(24), .24, audit=True)
    v = data["wide"]
    assert abs(v["G"]) < 1e-13
    assert abs(v["W"]-1) + abs(v["Q"]-1) < 1e-14
    assert abs(v["purity"] - 1/(2*pi)) < 1e-15
    assert data["wide"]["M_tail_bound_float"] < 1e-11
    assert abs(data["coarse"]["M"]-sqrt(8*pi)) <= data["coarse"]["M_tail_bound_float"]
    r, theta = .24, .43
    squeezed = h.squeeze(c, r, theta)
    ratio = squeezed[2]/squeezed[0]
    assert abs(ratio + np.exp(2j*theta)*np.tanh(r)/sqrt(2)) < 3e-15
    grid = h.adaptive_grid(squeezed, .2)
    assert abs(np.cos(grid.angle-theta)) < 1e-12
    assert grid.half[0] > grid.half[1] and grid.step[0] > grid.step[1]
    # Top level senses the finite-matrix boundary, even though the transform is unitary.
    assert abs(np.linalg.norm(h.squeeze(c, 1.2, 0))-1) < 5e-16
    true_projection = h.unit(h.gaussian_coefficients(len(c), 0., np.exp(-1.2)))
    assert np.linalg.norm(h.squeeze(c, 1.2, 0)-true_projection) > .02


def test_nonsmooth_mass_against_split_radial_integral():
    c = np.array([0, 1, 0.])
    rows = h.evaluation(c, h.mixing_blocks(3), .18, audit=True)
    exact = 4*np.exp(-.5)-1
    assert abs(rows["wide"]["B"]-exact) < 5e-4
    assert abs(rows["wide"]["W"]-1) < 1e-14
    assert abs(rows["wide"]["purity"] - 1/(2*pi)) < 1e-14
    assert abs(rows["wide"]["M"] - 2*pi) < 3e-5
    assert rows["wide"]["G"] == pytest.approx(rows["wide"]["M"]**2-8*pi*rows["wide"]["B"])
    assert abs(rows["wide"]["G"]-rows["wide"]["proxy"]) > 1e-11
    changes = runner.diagnostics(rows)
    for data in changes.values():
        assert abs(data["delta_G"]) <= data["abs_delta_M2"] + data["abs_delta_8piB"] + 2e-14


def test_kernel_from_independent_complex_fourier_integral():
    c = h.unit([1., .4-.3j, .15j, -.16])
    q, p = .34, -.53
    w, amp = h.fields(c, h.wigner_matrix(c, h.mixing_blocks(len(c))), [q], [p])
    ctx = mp.mp.clone()
    ctx.dps = 55
    def psi(x):
        return ctx.exp(-x*x/2)/ctx.pi**.25 * sum(
            ctx.mpc(a)*ctx.hermite(n, x)/ctx.sqrt(2**n*factorial(n)) for n,a in enumerate(c))
    def kernel(y):
        return ctx.re(psi(q+y)*psi(q-y).conjugate()*ctx.exp(-2j*p*y))
    expected = 2/ctx.pi*ctx.quad(kernel, [0, 1, 3, ctx.inf])
    assert abs(w.item()-float(expected)) < 1e-14
    z = ctx.mpc(q, -p)/ctx.sqrt(2)
    overlap = sum(ctx.mpc(a)*z**n/ctx.sqrt(factorial(n)) for n,a in enumerate(c))
    assert abs(amp.item()-float(abs(overlap)*ctx.exp(-abs(z)**2/2)/ctx.sqrt(2*ctx.pi))) < 1e-15


def test_gaussian_and_cubic_projection_against_independent_formulas():
    w, center = .73, 1.13
    expected = h.gaussian_coefficients(10, center, w)
    for n in (0, 1, 5, 9):
        def integrand(x):
            return (eval_hermite(n,x)*np.exp(-x*x/2-.5*((x-center)/w)**2)
                    /sqrt(pi*w*2**n*factorial(n)))
        assert abs(quad(integrand,-12,12,epsabs=2e-13)[0]-expected[n]) < 3e-14
    assert np.linalg.norm(h.base_ray("cubic", 10, dict(width=w, gamma=0.))
                          -h.unit(h.gaussian_coefficients(10, 0., w))) < 2e-14
    gamma = .14
    c = h.base_ray("cubic", 10, dict(width=w, gamma=gamma))
    assert np.max(abs(c[::2].imag)) + np.max(abs(c[1::2].real)) < 2e-14
    # Independent fixed-node Gauss-Hermite projection.
    nodes, weights = np.polynomial.hermite.hermgauss(100)
    x = nodes*sqrt(2/(1+w**-2))
    direct = [np.dot(weights, eval_hermite(n,x)*np.exp(1j*gamma*x**3))/sqrt(2**n*factorial(n))
              for n in range(10)]
    assert np.linalg.norm(c-h.unit(direct)) < 5e-13


def test_symbolic_fourier_and_sqrt_q_tail_scales():
    x, p, radius = sp.symbols("x p R", real=True)
    expected = sp.exp(-p**2) * sp.sqrt(sp.pi)
    gaussian = sp.integrate(sp.exp(-x*x-2*sp.I*p*x), (x, -sp.oo, sp.oo))
    assert sp.simplify(gaussian-expected) == 0
    primitive = sp.integrate(x*sp.exp(-x*x/4), x)
    assert sp.simplify(-primitive.subs(x,radius)-2*sp.exp(-radius**2/4)) == 0
    for rad in (0., 4., 9.):
        assert h.tail_sqrt_q([1.], rad) == pytest.approx(sqrt(8*pi)*np.exp(-rad**2/4))


def test_checkpoint_and_content_addressed_state():
    parent = runner.ROOT / "results" / "hunt"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        folder = Path(directory)
        config = dict(near=.001)
        state = np.array([.3+.1j, -.7+.5j])
        with closing(runner.open_ledger(folder, config)) as db:
            rel = runner.store_state(folder, state)
            assert np.array_equal(state, runner.load_state(folder, rel))
            row = dict(id="inner/test/0", family="orbit", phase="sample", shape={},
                       r=0., theta=.14, seconds=0., state=rel, coarse=dict(G=-.1))
            with db:
                db.execute("INSERT INTO trials VALUES (?, ?, NULL)", (row["id"], runner.encode(row)))
        with closing(runner.open_ledger(folder, config)) as db:
            assert runner.read_rows(db) == [(row, None)]
            s = runner.snapshot(db, folder, config)
            assert s["evaluations"] == s["signals"] == s["unique_states"] == 1
            assert json.loads((folder/"signals.json").read_text())[0]["state"] == rel
        with pytest.raises(ValueError, match="configuration differs"):
            runner.open_ledger(folder, dict(near=.0011))
        (folder/rel).write_text('{"coefficients":[["0","0"]]}', encoding="utf-8")
        with pytest.raises(ValueError, match="hash mismatch"):
            runner.load_state(folder, rel)


def test_reader_contention_and_dual_verifier_queue(monkeypatch):
    parent = runner.ROOT / "results" / "hunt"
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as directory:
        folder = Path(directory)
        original = runner.os.replace
        attempts = []

        def replace_after_reader_closes(src, dest):
            attempts.append(dest)
            if len(attempts) == 1:
                raise PermissionError("simulated transient reader")
            original(src, dest)

        monkeypatch.setattr(runner.os, "replace", replace_after_reader_closes)
        config = dict(near=.001)
        with closing(runner.open_ledger(folder, config)) as db:
            rel = runner.store_state(folder, np.array([1.+0j]))
            assert len(attempts) == 2
            row = dict(family="cat2", phase="sample", shape={}, r=0., theta=.14,
                       seconds=0., state=rel, coarse=dict(G=.002))
            values = {k:dict(G=g) for k,g in (("coarse", .002), ("dense", -.001),
                                               ("wide", .004), ("shifted", .0041))}
            audit = dict(values=values, changes={}, seconds=0.)
            for i in range(2):
                row["id"] = f"stage/cat2/{i}"
                db.execute("INSERT INTO trials VALUES (?, ?, ?)",
                           (row["id"], runner.encode(row), runner.encode(audit)))
            db.commit()
            runner.snapshot(db, folder, config, complete=True)
        q = runner.handoff(folder)
        assert len(q["routes"]) == 2
        assert q["unique"] == 1 and q["repeats_included"] == 2 and q["wide_negative"] == 0
        assert q["candidates"][0]["trial_ids"] == ["stage/cat2/0", "stage/cat2/1"]
        assert (runner.ROOT/q["candidates"][0]["input"]).is_file()
        assert len(json.loads((folder/"leaderboard.json").read_text())["ranked"]) == 1
