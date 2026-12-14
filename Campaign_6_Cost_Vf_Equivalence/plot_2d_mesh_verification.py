# -*- coding: utf-8 -*-
"""
Prints the complete 2D mesh verification audit from study4_2d_mesh_diagnostics.json
and renders Fig0_Study4_Transverse_Meshes_Verification.{pdf,png} in a legible
4-row x 2-column layout authored at true 1:1 A4 print scale (for LaTeX inclusion
at 0.84\textwidth = 5.27 in, fitting cleanly on one A4 page with caption).

Strictly enforces AGENTS.md rendered font minimums:
  - Column headers / panel titles : >= 9.0 pt rendered
  - X and Y axis labels           : >= 8.5 pt rendered
  - X and Y tick labels           : >= 7.5 pt rendered
  - Metric subtitles              : >= 7.5 pt rendered
"""

import os
import re
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPORT_FIG_DIR = os.path.join(SCRIPT_DIR, 'Report_figures')
os.makedirs(REPORT_FIG_DIR, exist_ok=True)
DIAG_JSON = os.path.join(SCRIPT_DIR, 'study4_2d_mesh_diagnostics.json')

TEXTWIDTH_IN = 6.27
LATEX_FRAC = 0.78
W_PRINT_IN = TEXTWIDTH_IN * LATEX_FRAC  # 4.891 in

with open(DIAG_JSON, 'r') as f:
    data = json.load(f)

print("=" * 125)
print("STUDY 4: 2D TRANSVERSE PURE-QUAD MESH QUALITY & PERIODICITY AUDIT")
print("=" * 125)
all_pass = True
for a in data['summary']:
    ok = (
        a['n_non_quad'] == 0
        and a['n_neg_jac'] == 0
        and a['lr_match']
        and a['bt_match']
        and a['lr_max_diff'] < 1e-4
        and a['bt_max_diff'] < 1e-4
        and a['area_err_pct'] < 0.5
        and abs(a['Vf_err_pct']) < 0.5
        and a['min_scaled_jac'] > 0.25
    )
    if not ok:
        all_pass = False
    tag = 'PASS' if ok else 'WARN'
    print(
        f"[{tag}] {a['shape']:10s} {a['packing']:10s} Vf={a['target_Vf']:.2f} | "
        f"Q={a['n_quads_2d']:4d} (F:{a['n_fib_quads_2d']:3d}/M:{a['n_mat_quads_2d']:4d}) | "
        f"nonQ={a['n_non_quad']} negJ={a['n_neg_jac']} | "
        f"minSJ={a['min_scaled_jac']:.3f} | ang=[{a['min_angle_deg']:4.1f},{a['max_angle_deg']:5.1f}] | "
        f"AR={a['max_aspect_ratio_2d']:4.2f} | "
        f"Vf_m={a['achieved_Vf']:.4f} ({a['Vf_err_pct']:+.2f}%) | "
        f"LR={a['n_left']:2d}/{a['n_right']:2d} BT={a['n_bot']:2d}/{a['n_top']:2d} | "
        f"d_min={a['d_min_um']:.3f} um"
    )
print("=" * 125)
print("OVERALL AUDIT:", "ALL PASSED!" if all_pass else "CHECK WARNINGS ABOVE!")

plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'mathtext.fontset': 'stix',
    'axes.edgecolor': '#374151',
    'axes.linewidth': 0.8,
    'xtick.color': '#1f2937',
    'ytick.color': '#1f2937',
    'text.color': '#111827',
    'figure.facecolor': 'white',
    'axes.facecolor': 'white',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
})

FS_COL = 9.8
FS_TITLE = 9.1
FS_AXIS = 8.8
FS_TICK = 7.9

summary_map = {(a['shape'], a['packing'], int(round(a['target_Vf'] * 100))): a for a in data['summary']}
cols = [('Triangular', 'Triangular', '(a) Rounded Triangular'),
        ('Trilobal', 'Triangular', '(b) Trilobal')]
vfs = [50, 55, 60, 64]

fig, axes = plt.subplots(4, 2, figsize=(5.05, 7.75), dpi=300)
fig.subplots_adjust(left=0.11, right=0.985, top=0.925, bottom=0.058, wspace=0.20, hspace=0.23)

for r_idx, vf_int in enumerate(vfs):
    for c_idx, (shape, pack, col_hdr) in enumerate(cols):
        ax = axes[r_idx, c_idx]
        key = f'{shape}_{pack}_Vf{vf_int:02d}'
        m = data['meshes'][key]
        audit = summary_map[(shape, pack, vf_int)]
        coords = {int(k): v for k, v in m['coords'].items()}

        fib_polys, mat_polys = [], []
        for conn, is_fib in m['elements']:
            poly = [coords[n] for n in conn]
            if is_fib:
                fib_polys.append(poly)
            else:
                mat_polys.append(poly)

        pc_mat = PolyCollection(mat_polys, facecolors='#dceaf6', edgecolors='#4a6d8c', linewidths=0.25)
        pc_fib = PolyCollection(fib_polys, facecolors='#244b6e', edgecolors='#102a43', linewidths=0.25)
        ax.add_collection(pc_mat)
        ax.add_collection(pc_fib)

        W, H = m['W'], m['H']
        ax.plot([-W / 2, W / 2, W / 2, -W / 2, -W / 2],
                [-H / 2, -H / 2, H / 2, H / 2, -H / 2],
                color='#b91c1c', lw=1.05, zorder=5)
        ax.set_xlim(-W / 2 - 0.55, W / 2 + 0.55)
        ax.set_ylim(-H / 2 - 0.55, H / 2 + 0.55)
        ax.set_aspect('equal')
        ax.set_xticks([-6, -3, 0, 3, 6])
        ax.set_yticks([-4, 0, 4])
        ax.tick_params(labelsize=FS_TICK, length=2.8, pad=2.2)

        if c_idx == 0:
            ax.set_ylabel(r'$Y\ [\mu\mathrm{m}]$', fontsize=FS_AXIS, fontweight='bold', labelpad=3.0)
        if r_idx == len(vfs) - 1:
            ax.set_xlabel(r'$X\ [\mu\mathrm{m}]$', fontsize=FS_AXIS, fontweight='bold', labelpad=3.0)
        else:
            ax.set_xticklabels([])

        # Clean single-line panel header: Vf and d_min only
        ax.text(
            0.5, 1.035,
            rf'$V_f = {vf_int}\%\ (d_{{\min}} = {audit["d_min_um"]:.2f}\,\mu\mathrm{{m}})$',
            transform=ax.transAxes, ha='center', va='bottom',
            fontsize=FS_TITLE, color='#111827'
        )

# Column headers cleanly centered over top row panels
for c_idx, (_, _, col_hdr) in enumerate(cols):
    pos = axes[0, c_idx].get_position()
    cx = 0.5 * (pos.x0 + pos.x1)
    fig.text(cx, pos.y1 + 0.036, col_hdr, ha='center', va='bottom',
             fontsize=FS_COL, fontweight='bold', color='#003d73')

for target_dir in (SCRIPT_DIR, REPORT_FIG_DIR):
    fig.savefig(os.path.join(target_dir, 'Fig0_Study4_Transverse_Meshes_Verification.png'),
                dpi=300, bbox_inches='tight', pad_inches=0.04)
    fig.savefig(os.path.join(target_dir, 'Fig0_Study4_Transverse_Meshes_Verification.pdf'),
                bbox_inches='tight', pad_inches=0.04)
plt.close(fig)

rep_pdf = os.path.join(REPORT_FIG_DIR, 'Fig0_Study4_Transverse_Meshes_Verification.pdf')
with open(rep_pdf, 'rb') as f:
    raw = f.read()
m_box = re.search(rb'/MediaBox\s*\[\s*([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s+([-\d.]+)\s*\]', raw)
x0, y0, x1, y1 = [float(v) for v in m_box.groups()]
w_in, h_in = (x1 - x0) / 72.0, (y1 - y0) / 72.0
scale = W_PRINT_IN / w_in
print(f"\nSaved verification figures in source folder and Report_figures/:")
print(f"  -> {rep_pdf}")
print(f"  PDF MediaBox : {w_in:.3f} x {h_in:.3f} in (scale at {LATEX_FRAC:.2f}\\textwidth = {W_PRINT_IN:.2f} in -> {scale:.3f}x)")
print(f"  Printed size : {w_in * scale:.3f} x {h_in * scale:.3f} in")
for tier, pt, req in [('title', FS_TITLE, 9.0), ('axis', FS_AXIS, 8.5), ('tick', FS_TICK, 7.5)]:
    rend = pt * scale
    status = 'PASS' if rend >= req else 'FAIL'
    print(f"  [{status}] {tier:8s}: mpl={pt:4.1f} pt -> rendered={rend:4.2f} pt (min {req:.1f} pt)")
    if rend < req:
        raise AssertionError(f"{tier} rendered font below minimum!")
