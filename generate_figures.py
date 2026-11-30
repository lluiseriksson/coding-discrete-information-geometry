"""Generate publication-quality vector figures for Track BD (ARR-2026-5879MBYBJY9YGAK5)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from coding_info_suite import (
    thm21_ratio_bounds,
    h_q,
    bdmc_polar_stats,
    thm51_peeling_bounds,
)

ROOT = Path(__file__).resolve().parent
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(exist_ok=True)


def make_figures() -> None:
    plt.rcParams.update({
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    # ------------------------------------------------------------------
    # Figure 1: (a) Thm 2.1 Hamming ball GV gain vs n (theta = 0.2, q = 2, 3, 4)
    #           (b) Thm 4.1 Polar Z(W^-) Le Cam ceiling vs Arikan on BSC(p)
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)

    ns = np.array([25, 50, 100, 200, 350, 500, 750, 1000])
    for q, col, mk in [(2, "#0B5394", "o"), (3, "#0F766E", "s"), (4, "#7C3AED", "^")]:
        gains = []
        for n in ns:
            t = int(round(0.2 * n))
            theta = t / n
            _, _, ub_r = thm21_ratio_bounds(int(n), t, q)
            log_ent = n * h_q(theta, q) * math.log(q)
            log_stirling_ub = log_ent - 0.5 * math.log(2.0 * math.pi * n * theta * (1.0 - theta))
            gains.append(math.exp(log_ent - (log_stirling_ub + math.log(ub_r))))
        ax1.plot(ns, gains, color=col, marker=mk, ms=4.5, lw=1.9, label=rf"$q = {q}$ ($\theta = 0.20$)")

    ax1.set_xlabel(r"Block length $n$")
    ax1.set_ylabel(r"GV tightening gain over $q^{n(1-H_q(\theta))}$")
    ax1.set_title(r"(a) Non-asymptotic Hamming-ball GV gain ($\Theta(\sqrt{n})$)")
    ax1.legend(loc="upper left", frameon=True, framealpha=0.92)
    ax1.grid(True, alpha=0.25)

    ps = np.linspace(0.002, 0.35, 180)
    z_exact = []
    z_arikan = []
    z_lecam = []
    for p in ps:
        st = bdmc_polar_stats(np.array([1.0]), np.array([1.0 - 2.0 * float(p)]))
        z_exact.append(st["Z_minus"])
        z_arikan.append(st["arikan_Z_minus_ub"])
        z_lecam.append(st["lecam_Z_minus_ub"])

    ax2.plot(ps, z_arikan, color="#B45309", lw=1.9, ls="--", label="Ar\u0131kan bound $2Z - Z^2$")
    ax2.plot(ps, z_lecam, color="#0B5394", lw=2.3, label=r"Thm. 4.1 Le Cam $\sqrt{1 - \Delta_{\mathrm{LC}}^2}$ (exact on BSC)")
    ax2.plot(ps, z_exact, color="#111827", lw=1.2, ls=":", label=r"Exact $Z(W^-)$ on $\mathrm{BSC}(p)$")
    ax2.set_xlabel(r"BSC crossover probability $p$")
    ax2.set_ylabel(r"Minus-channel Bhattacharyya $Z(W^-)$")
    ax2.set_title(r"(b) Polar $Z(W^-)$ ceiling on $\mathrm{BSC}(p)$ (up to $\sqrt{2}\times$ tighter)")
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)
    ax2.grid(True, alpha=0.25)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig1_hamming_and_polar.pdf", bbox_inches="tight")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: (a) Thm 4.1 Polar split I(W^+) - I(W^-) sandwich on BSC(p)
    #           (b) Thm 5.1 Heavy-prefix Huffman redundancy vs Gallager 1978
    # ------------------------------------------------------------------
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 3.85), dpi=300)

    ps2 = np.linspace(0.005, 0.495, 180)
    sp_ex, sp_bec, sp_lc = [], [], []
    for p in ps2:
        st = bdmc_polar_stats(np.array([1.0]), np.array([1.0 - 2.0 * float(p)]))
        sp_ex.append(st["split"])
        sp_bec.append(st["split_bec_ub"])
        sp_lc.append(st["split_lecam_lb"])

    ax1.plot(ps2, sp_bec, color="#B91C1C", lw=1.8, ls="--", label=r"BEC ceiling $2I(1-I)$ ($\mathrm{Var}_w = 0$)")
    ax1.plot(ps2, sp_ex, color="#0B5394", lw=2.2, label=r"Exact split $2I(1-I) - 2\mathrm{Var}_w(\mu_K)$")
    ax1.plot(ps2, sp_lc, color="#0F766E", lw=1.9, ls="-.", label=r"Thm. 4.1 Le Cam floor $2(1-\Delta_{\mathrm{LC}})I$")
    ax1.fill_between(ps2, sp_lc, sp_bec, color="#0B5394", alpha=0.08)
    ax1.set_xlabel(r"BSC crossover probability $p$")
    ax1.set_ylabel(r"Polarization split $I(W^+) - I(W^-)$ (bits)")
    ax1.set_title(r"(a) Exact polarization-split variance sandwich on $\mathrm{BSC}(p)$")
    ax1.legend(loc="upper right", frameon=True, framealpha=0.92, borderpad=0.65, handlelength=2.0, handletextpad=0.7)
    ax1.grid(True, alpha=0.25)

    # Panel (b): Grouped bar comparison on 4 benchmark distributions (log scale)
    res = json.loads((ROOT / "results.json").read_text(encoding="utf-8"))
    b = res["theorem_51"]["benchmarks"]
    labels = ["Geom(0.45)\n(m=10, k=9)", "Geom(0.40)\n(m=12, k=11)", "Mixed-3+U9\n(m=12, k=3)", "Mixed-5+U10\n(m=15, k=5)"]
    keys = ["geom_045_m10", "geom_040_m12", "mixed_3_plus_u9", "mixed_5_plus_u10"]
    g_std = [b[k]["gallager_std"] for k in keys]
    g_half = [b[k]["gallager_half"] for k in keys]
    our_ub = [b[k]["R_ub"] for k in keys]
    r_ex = [b[k]["R_exact"] for k in keys]

    x = np.arange(len(labels))
    w = 0.20
    ax2.bar(x - 1.5 * w, g_std, width=w, color="#9CA3AF", label=r"Gallager $p_1 + \sigma_0$")
    ax2.bar(x - 0.5 * w, g_half, width=w, color="#D97706", label=r"Gallager $2 - p_1 - h_2(p_1)$")
    ax2.bar(x + 0.5 * w, our_ub, width=w, color="#0B5394", label=r"Thm. 5.1 $k$-stage upper")
    ax2.bar(x + 1.5 * w, r_ex, width=w, color="#0F766E", label=r"Exact Huffman $R(p)$")
    ax2.set_yscale("log")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.0)
    ax2.set_ylabel("Redundancy $R(p) = L^*(p) - H(p)$ (bits)")
    ax2.set_title("(b) Heavy-prefix Huffman peeling vs. Gallager (1978)")
    ax2.set_ylim(3e-3, 5.5)
    ax2.legend(loc="upper center", ncol=2, frameon=True, framealpha=0.94, fontsize=7.3)
    ax2.grid(True, axis="y", which="both", alpha=0.22)

    fig.tight_layout(w_pad=2.2)
    fig.savefig(FIG_DIR / "fig2_polar_split_and_huffman.pdf", bbox_inches="tight")
    plt.close(fig)
    print("GENERATED BOTH VECTOR PDF FIGURES FOR TRACK BD!")


if __name__ == "__main__":
    make_figures()
