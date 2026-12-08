"""Figures are illustrative. Strict tests use rational or directed arithmetic."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import ive
from scipy.stats import ncx2


def save(fig, folder, name):
    for extension in ("pdf", "png"):
        fig.savefig(folder/f"{name}.{extension}", dpi=170)
    plt.close(fig)


def main():
    out = Path(__file__).resolve().parents[1]/"results"/"figures"
    out.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 10, "pdf.fonttype": 42})
    teal, blue, orange = "#146661", "#335c89", "#ab5624"
    fig, (left, right) = plt.subplots(1, 2, figsize=(10.4, 4.4), layout="constrained")
    for ax in [left, right]:
        ax.grid(alpha=.17)
        ax.set_axisbelow(True)
    p = np.geomspace(.002, 1, 400)
    lam = (1/p-1)/2
    mean = np.sqrt(np.pi/2)*((1+lam)*ive(0, lam/2) + lam*ive(1, lam/2))
    x, w = np.polynomial.legendre.leggauss(36)
    delta = .5*sum(wi*ncx2.cdf((1+xi)/2, 2, 2*lam) for xi, wi in zip(x, w))
    g = 8*np.pi*p*(mean**2-1-2*lam-2*delta)
    left.loglog(p, g, color=teal, lw=2.6, label="Full-plane integral")
    for mask, values, color, label in [
        (lam >= 4, 1/(8*(lam+1))-.5*np.exp(-5*lam/6), blue, "Gaussian variance bound"),
        (lam <= 4, .069*np.exp(-2*lam), orange, "Rational series bound")]:
        left.loglog(p[mask], (8*np.pi*p*values)[mask], "--", color=color, lw=1.8, label=label)
    left.axvline(1/9, color="0.5", ls=":", lw=1)
    left.set(xlabel=r"One-photon probability  $|c_1|^2$", ylabel=r"Gap  $G$",
             title="Vacuum and one-photon superpositions")
    left.legend(fontsize=8, loc="upper left")
    radii = np.linspace(1.5, 9, 320)
    missed = np.exp(-radii**2/4)
    magnitude = 8*np.pi*(2*missed-missed**2-np.exp(-radii**2))
    right.semilogy(radii, magnitude, color=orange, lw=2.4)
    right.set(xlabel=r"Disk radius in $(q,p)$", ylabel=r"Spurious deficit  $-G_{\rm disk}$",
              title="Vacuum with both integrals clipped")
    right.text(.06, .10, r"Exact full-plane value: $G=0$", transform=right.transAxes, color=teal)
    save(fig, out, "qubit_and_tail")


if __name__ == "__main__":
    main()
