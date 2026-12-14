"""
Generate Figure 5.9 (Orthogonal three-block (Vf, rf, gY) decoupling design matrix)
from study3_results_summary.csv at true 1:1 A4 print scale (\textwidth = 6.27 in).

Saves both source-folder archive copies (PNG + PDF) and Report_figures/ copies.
Strictly enforces AGENTS.md rendered font minimums:
  - Axis labels : >= 8.5 pt rendered
  - Tick labels : >= 7.5 pt rendered
  - Legend/text : >= 7.5 pt rendered
"""

import os
import re
import math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if "__file__" in locals() else os.getcwd()
REPORT_FIG_DIR = os.path.join(SCRIPT_DIR, "Report_figures")
os.makedirs(REPORT_FIG_DIR, exist_ok=True)

TEXTWIDTH_IN = 6.27
AU_BLUE = "#003d73"
TEAL = "#0f766e"
CRIMSON = "#b91c1c"
AMBER = "#b45309"
SLATE = "#475569"
GRID_GRAY = "#d1d5db"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "mathtext.fontset": "stix",
    "axes.edgecolor": "#374151",
    "axes.linewidth": 0.85,
    "xtick.color": "#1f2937",
    "ytick.color": "#1f2937",
    "text.color": "#111827",
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

FS_AXIS = 9.0
FS_TICK = 8.1
FS_LEG = 7.9
FS_ANNO = 8.0


def read_pdf_mediabox_in(pdf_path):
    with open(pdf_path, "rb") as f:
        data = f.read()
    m = re.search(rb"/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]", data)
    x0, y0, x1, y1 = [float(v) for v in m.groups()]
    return (x1 - x0) / 72.0, (y1 - y0) / 72.0


def main():
    csv_path = os.path.join(SCRIPT_DIR, "study3_results_summary.csv")
    df_s3 = pd.read_csv(csv_path)

    fig, ax = plt.subplots(figsize=(6.22, 3.68), dpi=300)
    fig.subplots_adjust(left=0.105, right=0.985, top=0.97, bottom=0.145)

    vf_dense = np.linspace(0.48, 0.76, 200)
    for r_val, ls_str in [(2.5, ":"), (3.6, "-"), (5.0, "--")]:
        g_sq_curve = 2.0 * r_val * (np.sqrt(math.pi / (4.0 * vf_dense)) - 1.0)
        ax.plot(vf_dense * 100.0, g_sq_curve, ls=ls_str, color="#94a3b8", lw=1.0, alpha=0.75, zorder=1)

    sq = df_s3[df_s3["packing"] == "square"]
    hy = df_s3[df_s3["packing"] == "hex_y"]

    markers_r = [
        (2.5, "v", TEAL, "2.5"),
        (3.6, "o", AU_BLUE, "3.6"),
        (5.0, "s", CRIMSON, "5.0"),
    ]
    h_sq, h_hy = [], []
    for r_val, mk, col, r_lbl in markers_r:
        sub_sq = sq[np.isclose(sq["rf_um"], r_val)]
        sub_hy = hy[np.isclose(hy["rf_um"], r_val)]
        sc1 = ax.scatter(
            sub_sq["Vf"] * 100.0, sub_sq["g_y_um"],
            marker=mk, s=46, facecolor=col, edgecolor="white", lw=0.65, zorder=5,
            label=r"Sq ($r_f = " + r_lbl + r"\,\mu\mathrm{m}$)"
        )
        sc2 = ax.scatter(
            sub_hy["Vf"] * 100.0, sub_hy["g_y_um"],
            marker=mk, s=46, facecolor="white", edgecolor=col, lw=1.35, zorder=5,
            label=r"Hex Y ($r_f = " + r_lbl + r"\,\mu\mathrm{m}$)"
        )
        h_sq.append(sc1)
        h_hy.append(sc2)

    # Reference block lines
    ax.axvline(68.0, color=AMBER, ls="-.", lw=1.2, zorder=2)
    ax.axhline(0.538, color=AU_BLUE, ls=":", lw=1.1, zorder=2)
    ax.axhline(1.115, color=TEAL, ls=":", lw=1.1, zorder=2)

    # Clean, non-overlapping block annotations with proper LaTeX math
    ax.text(
        68.5, 1.88,
        "Block B\n" + r"($V_f = 68\%$ fixed)",
        fontsize=FS_ANNO, color=AMBER, fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88),
        zorder=7
    )
    ax.text(
        49.4, 0.62,
        r"Block C: matched Sq ($g_Y = 0.54\,\mu\mathrm{m}$)",
        fontsize=FS_ANNO, color=AU_BLUE, fontweight="bold", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
        zorder=7
    )
    ax.text(
        49.4, 1.20,
        r"Block C: matched Hex Y ($g_Y = 1.12\,\mu\mathrm{m}$)",
        fontsize=FS_ANNO, color=TEAL, fontweight="bold", ha="left", va="bottom",
        bbox=dict(boxstyle="round,pad=0.10", fc="white", ec="none", alpha=0.88),
        zorder=7
    )
    ax.annotate(
        "Block A\n" + r"($r_f = 3.6\,\mu\mathrm{m}$ sweep)",
        xy=(55.2, 2.08), xytext=(57.4, 2.62),
        fontsize=FS_ANNO, color=AU_BLUE, fontweight="bold", ha="left", va="center",
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88),
        arrowprops=dict(arrowstyle="->", color=AU_BLUE, lw=0.95, mutation_scale=8.0, shrinkB=4),
        zorder=7
    )

    ax.set_xlim(48.8, 76.2)
    ax.set_ylim(0.0, 3.05)
    ax.grid(True, ls=":", color=GRID_GRAY, lw=0.75, zorder=0)
    ax.set_xlabel(r"Fiber Volume Fraction, $V_f\ [\%]$", fontsize=FS_AXIS, fontweight="bold")
    ax.set_ylabel(r"Active Matrix Clearance, $g_Y\ [\mu\mathrm{m}]$", fontsize=FS_AXIS, fontweight="bold")
    ax.tick_params(labelsize=FS_TICK)

    leg = ax.legend(
        handles=h_sq + h_hy, loc="upper right", bbox_to_anchor=(0.988, 0.982),
        fontsize=FS_LEG, ncol=2, frameon=True, framealpha=0.96, facecolor="white",
        edgecolor="#cbd5e1", columnspacing=0.9, handletextpad=0.35, labelspacing=0.28, borderpad=0.36
    )
    leg.set_zorder(20)

    for target_dir in (SCRIPT_DIR, REPORT_FIG_DIR):
        fig.savefig(os.path.join(target_dir, "Fig0_Decoupling_Design_Matrix.png"),
                    dpi=300, bbox_inches="tight", pad_inches=0.04)
        fig.savefig(os.path.join(target_dir, "Fig0_Decoupling_Design_Matrix.pdf"),
                    bbox_inches="tight", pad_inches=0.04)
    plt.close(fig)

    rep_pdf = os.path.join(REPORT_FIG_DIR, "Fig0_Decoupling_Design_Matrix.pdf")
    w_in, h_in = read_pdf_mediabox_in(rep_pdf)
    scale = TEXTWIDTH_IN / w_in
    print(f"[SUCCESS] Saved {rep_pdf}")
    print(f"  PDF MediaBox : {w_in:.3f} x {h_in:.3f} in (scale at 6.27 in = {scale:.3f}x)")
    print(f"  Printed size : {w_in * scale:.3f} x {h_in * scale:.3f} in")
    for tier, pt, req in [("axis", FS_AXIS, 8.5), ("tick", FS_TICK, 7.5), ("internal", min(FS_LEG, FS_ANNO), 7.5)]:
        rend = pt * scale
        status = "PASS" if rend >= req else "FAIL"
        print(f"  [{status}] {tier:8s}: mpl={pt:4.1f} pt -> rendered={rend:4.2f} pt (min {req:.1f} pt)")
        if rend < req:
            raise AssertionError(f"{tier} font below minimum!")


if __name__ == "__main__":
    main()
