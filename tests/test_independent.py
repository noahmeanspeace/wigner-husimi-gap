from decimal import Decimal
from hashlib import sha256
import json
from math import factorial
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import mpmath as mp
import pytest
import sympy as sp

from src.independent_check import certify, direct_grid, direct_integral
from scripts.independent_certify import _grid_errors, _signals


def state(*pairs):
    return {"coefficients": [list(pair) for pair in pairs]}


def contains(pair, value):
    return Decimal(pair[0]) <= Decimal(value) <= Decimal(pair[1])


def test_bargmann_and_parity_kernel_identities():
    r, t = sp.symbols("r t", real=True, nonnegative=True)
    for n in range(5):
        for m in range(n+1):
            derivative = sum(
                (-1)**k * sp.sqrt(factorial(m)*factorial(n)) * r**(m+n-2*k)
                / (factorial(k)*factorial(m-k)*factorial(n-k)) for k in range(m+1)
            )
            displacement = ((-1)**m * sp.sqrt(sp.factorial(m)/sp.factorial(n))
                            * r**(n-m) * sp.assoc_laguerre(m, n-m, r*r))
            assert sp.simplify(derivative - displacement) == 0
        diagonal = (-1)**n * sp.laguerre(n, 2*t)
        assert sp.integrate(sp.exp(-t)*diagonal, (t, 0, sp.oo)) == 1
        assert sp.integrate(sp.exp(-2*t)*diagonal**2, (t, 0, sp.oo)) == sp.Rational(1, 2)
        assert sp.integrate(sp.exp(-t)*t**n / sp.factorial(n), (t, 0, sp.oo)) == 1


def test_vacuum_and_four_budgets():
    result = certify(state(("3","-4"), ("0","0")))
    assert result["G_low"] == result["G_high"] == "0"
    assert result["H"] == result["W_L1"] == ["1", "1"]
    budget = result["budget"]
    assert len(budget) == 4
    assert budget["state_and_normalization"]["raw_norm_squared_exact"] == "25"
    assert budget["phase_space_tail"]["omitted_sqrt_Q"] == "0"
    assert budget["quadrature_and_rounding"]["total_G_width_upper_including_analytic_slack"] == "0"


@pytest.mark.parametrize("n", [1, 2])
def test_fock_outward_decimal_bounds(n):
    vec = state(*([("0","0")]*n), ("-.4",".3"))
    result = certify(vec)
    ctx = mp.mp.clone()
    ctx.dps = 100
    if n == 1:
        l1 = 4*ctx.exp(-ctx.one/2)-1
        h2 = ctx.pi/2
    else:
        a, b = 1-1/ctx.sqrt(2), 1+1/ctx.sqrt(2)
        l1 = 1+2*((1+2*b*b)*ctx.exp(-b)-(1+2*a*a)*ctx.exp(-a))
        h2 = ctx.mpf(2)
    assert contains(result["W_L1"], ctx.nstr(l1, 95))
    assert contains([result["G_low"], result["G_high"]], ctx.nstr(8*ctx.pi*(h2-l1), 95))


@pytest.mark.parametrize("vec", [
    state(("1","0"), (".08",".06")),
    state(("1","0"), ("0","0"), (".24","-.32")),
    state(("0","0"), ("-2","1"), ("3","2")),
])
def test_sparse_direct_integrals_and_strict_bounds(vec):
    bounds = certify(vec)
    check = direct_integral(vec)
    assert check["all_absolute_changes_below_1e-50"]
    assert check["rigorous"] is False
    fine = check["runs"][-1]
    for key in ("H", "W_L1"):
        assert contains(bounds[key], fine[key])
    assert contains([bounds["G_low"], bounds["G_high"]], fine["G"])
    if vec["coefficients"][1] == [".08",".06"]:
        assert Decimal(bounds["G_low"]) > Decimal(".00125699612")
        assert Decimal(bounds["G_high"]) < Decimal(".00125699646")
        budget = bounds["budget"]["quadrature_and_rounding"]
        assert Decimal(budget["propagated_G_endpoint_error_upper"]) < Decimal("1e-58")
        # Shift the Gaussian to the negative disk. The radial law is Rice,
        # supplying a geometrically distinct reference for both direct integrals.
        ctx = mp.mp.clone()
        ctx.dps = 90
        d = ctx.mpf(10)
        z = d*d/4
        h = (ctx.sqrt(ctx.pi/202)*ctx.exp(-z) *
             ((1+2*z)*ctx.besseli(0, z)+2*z*ctx.besseli(1, z)))
        l1 = 1 + 2*ctx.exp(-d*d/2)/101 * ctx.quad(
            lambda r: r*(1-r*r)*ctx.exp(-r*r/2)*ctx.besseli(0, d*r), [0, 1])
        assert abs(ctx.mpf(fine["H"])-h) < ctx.mpf("1e-70")
        assert abs(ctx.mpf(fine["W_L1"])-l1) < ctx.mpf("1e-70")


def test_quartic_limit_stays_resolved_under_extreme_cancellation():
    for epsilon in ("0.1", "1e-6", "1e-100"):
        result = certify(state(("0","-2"), (str(2*Decimal(epsilon)),"0")))
        ctx = mp.mp.clone()
        ctx.dps = 100
        scale = ctx.pi*ctx.mpf(epsilon)**4/(1+ctx.mpf(epsilon)**2)
        assert ctx.mpf(result["G_low"]) >= scale * ctx.mpf("0.24999")
        assert ctx.mpf(result["G_high"]) <= scale * ctx.mpf("16.00001")
    # At a resolved small ratio the leading asymptote is 4*pi*epsilon^4.
    result = certify(state(("1","0"), ("1e-4","0")))
    for key in ("G_low", "G_high"):
        assert abs(ctx.mpf(result[key])/(4*ctx.pi*ctx.mpf("1e-16"))-1) < ctx.mpf("1e-7")


def test_dense_direct_precision_is_not_mesh_accuracy():
    vec = state(("1","0"), ("-.3",".05"), (".4",".22"))
    bounds = certify(vec)
    direct = direct_integral(vec, order=10)
    assert direct["runs"][1]["radial_order"] == 20
    assert direct["runs"][1]["angle_count"] == 40
    assert not direct["all_absolute_changes_below_1e-50"]
    assert Decimal(direct["absolute_changes"]["G"]) < 1
    assert contains([bounds["G_low"], bounds["G_high"]], direct["runs"][1]["G"])
    fixed = direct_grid(vec, 20, 40, dps=76)
    for k in ("H","W_L1","G"):
        assert abs(Decimal(fixed[k])-Decimal(direct["runs"][1][k])) < Decimal("1e-70")


def test_grid_refinement_keeps_signed_original_misses_and_requires_stability():
    runs = [dict(G=value,H="1",W_L1="1",working_digits=76,radial_order=order,angle_count=2*order)
            for value,order in [(".12",20),(".22",40),(".152",80),(".151",160)]]
    bounds = [".15",".17"]
    checks, threshold, done = _grid_errors(runs[:-1],bounds)
    assert not done and Decimal(threshold)==Decimal(".002")
    assert [Decimal(r["distance_outside"]) for r in checks]==list(map(Decimal,[".03",".05","0"]))
    checks, _, done = _grid_errors(runs,bounds)
    assert done and [r["inside"] for r in checks]==[False,False,True,True]
    assert list(map(Decimal,checks[1]["estimate_minus_true_G_interval"]))==list(map(Decimal,[".05",".07"]))
    assert Decimal(checks[-1]["absolute_G_error_upper_from_certificate"])==Decimal(".019")


def test_exact_decimal_scaling_and_untrusted_metadata():
    v1 = state(("1",".5"), ("0","0"), (".75","-2"))
    v2 = state(("-.5","1"), ("0","0"), ("2",".75"))
    v2.update({"G_low": "-999", "G_high": "-998", "tail": "999"})
    assert certify(v1) == certify(v2)
    assert certify(state(("1e-50","0")))["G_high"] == "0"


def test_batch_coverage_uses_references_and_checks_coefficient_hash():
    archive = Path(__file__).resolve().parents[1]/"results"/"independent"
    archive.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=archive) as tmp:
        folder = Path(tmp)
        raw = json.dumps(state(("1","0"))).encode()
        name = sha256(raw).hexdigest() + ".json"
        (folder/name).write_bytes(raw+b"\n")
        equivalent = json.dumps(state(("0","2"), ("0","0"))).encode()
        alias = sha256(equivalent).hexdigest() + ".json"
        (folder/alias).write_bytes(equivalent)
        signals = folder/"signals.json"
        signals.write_text(json.dumps([{"state": name, "G": -100}]*3 + [{"state": alias}]), encoding="utf-8")
        args = SimpleNamespace(input=signals, signals=folder/"out", bounds_only=True,
                               digits=60, with_primary=True)
        report = _signals(args)
        assert report["signal_rows"] == 4 and report["unique_states"] == 1
        row, = report["states"]
        assert row["references"] == 4 and row["intersection"] == ["0","0"]
        assert {row["state"], *row["equivalent_states"]} == {name, alias}
        assert (args.signals/row["primary_file"]).is_file()
        assert (args.signals/row["independent_file"]).is_file()
        (folder/name).write_text(json.dumps(state(("0","1"))), encoding="utf-8")
        with pytest.raises(ValueError, match="hash mismatch"):
            _signals(args)


@pytest.mark.parametrize("bad", [[], [["0","0"]], [["nan","0"]], [[1,"0"]], [["1/3","0"]], [["0"]]])
def test_invalid_coefficients(bad):
    with pytest.raises(ValueError):
        certify({"coefficients": bad})
