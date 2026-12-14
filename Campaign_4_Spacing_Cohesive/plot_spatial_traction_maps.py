# ==============================================================================
# Publication Figures 12-15: Spatial Midspan Interfacial Traction Maps
#
# Generates 4 figures (300 DPI) from midspan_spatial_tractions.json:
#   Fig12: Normal Traction (tn) across ALL 18 models (3 x 6 Matrix)
#   Fig13: Normal Traction (tn) Detailed 2x2 View (#09 Square + #16-#18 Pre-Peak)
#   Fig14: Shear Traction (ts) across ALL 18 models (3 x 6 Matrix)
#   Fig15: Shear Traction (ts) Detailed 2x2 View (#09 Square + #16-#18 Pre-Peak)
#
# Usage:
#   python plot_spatial_traction_maps.py
# ==============================================================================
import os
import json
import math
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__)) if '__file__' in locals() else os.getcwd()
JSON_PATH = os.path.join(SCRIPT_DIR, "midspan_spatial_tractions.json")

plt.rcParams['font.sans-serif'] = 'DejaVu Sans'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

R_UM = 3.6


def draw_rve_guides(ax, entry, draw_ghosts=True, ghost_alpha=0.22):
    """Draws the dashed RVE box and faint ghost neighbor fiber outlines."""
    hy, hz = entry['hy'], entry['hz']
    rect = mpatches.Rectangle((-hz, -hy), 2.0 * hz, 2.0 * hy,
                              fill=False, edgecolor='black', linestyle='--', linewidth=1.3, zorder=2)
    ax.add_patch(rect)

    if draw_ghosts:
        # Ghost neighbor centers around the periodic RVE
        if entry['type'] == 'square':
            ghost_centers = [(0, 2*hy), (0, -2*hy), (2*hz, 0), (-2*hz, 0),
                             (2*hz, 2*hy), (2*hz, -2*hy), (-2*hz, 2*hy), (-2*hz, -2*hy)]
        else:
            ghost_centers = [(0, 2*hy), (0, -2*hy), (2*hz, 0), (-2*hz, 0),
                             (hz, hy), (hz, -hy), (-hz, hy), (-hz, -hy)]
        for gz, gy in ghost_centers:
            circ = mpatches.Circle((gz, gy), R_UM, fill=False, edgecolor='#95A5A6',
                                   linestyle=':', linewidth=0.9, alpha=ghost_alpha, zorder=1)
            ax.add_patch(circ)


def smart_offset(z_pt, y_pt, entry, prefer_top=True):
    """Places annotation text cleanly in open margin outside fibers."""
    hy, hz = entry['hy'], entry['hz']
    # If wide cell (Config Y), vertical bands |y| > 4.2 are completely open
    if entry['ar'] > 1.1:
        y_dir = 1.0 if y_pt >= 0 else -1.0
        ty = y_dir * 6.3
        tz = max(-6.0, min(6.0, z_pt + (1.6 if z_pt <= 0 else -1.6)))
        return tz, ty
    # If tall cell (Config Z), horizontal bands |z| > 4.2 are open
    if entry['ar'] < 0.9:
        z_dir = 1.0 if z_pt >= 0 else -1.0
        tz = z_dir * 6.0
        ty = max(-6.5, min(6.5, y_pt + (1.2 if y_pt >= 0 else -1.2)))
        return tz, ty
    # Isotropic (Square / Diamond)
    if abs(y_pt) >= abs(z_pt):
        ty = 6.2 if y_pt >= 0 else -6.2
        tz = 3.2 if z_pt >= 0 else -3.2
    else:
        tz = 6.2 if z_pt >= 0 else -6.2
        ty = 2.4 if y_pt >= 0 else -2.4
    return tz, ty


def plot_all18_grid(db, mode):
    """Plots 3x6 grid across all 18 Study 1 models for either tn or ts."""
    fig, axes = plt.subplots(3, 6, figsize=(20.5, 11.4), dpi=300)
    fig.subplots_adjust(left=0.045, right=0.905, top=0.885, bottom=0.065, wspace=0.14, hspace=0.28)

    if mode == 'tn':
        cmap = plt.cm.coolwarm
        vmin, vmax = -150.0, 150.0
        cb_label = r'Interface Normal Traction $t_n$ [MPa]  (Red: Peeling Tension, Blue: Direct Compression)'
        suptitle = r'Figure 12: Spatial Distribution of Interface Normal Traction $t_n$ Across All 18 Study 1 Models (Peak Load, Midspan)'
        out_name = 'Fig12_Spatial_Normal_Traction_All18.png'
    else:
        cmap = plt.cm.YlOrRd
        vmin, vmax = 0.0, 48.0
        cb_label = r'Interface Resultant Shear Traction $\tau_s$ [MPa]  (Camarena $S_{\mathrm{int}} = 85.0\ \mathrm{MPa}$)'
        suptitle = r'Figure 14: Spatial Distribution of Interface Shear Traction $\tau_s$ Across All 18 Study 1 Models (Peak Load, Midspan)'
        out_name = 'Fig14_Spatial_Shear_Traction_All18.png'

    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    last_sc = None

    for idx in range(1, 19):
        mid = '%02d' % idx
        entry = db[mid]
        r_idx = (idx - 1) // 6
        c_idx = (idx - 1) % 6
        ax = axes[r_idx, c_idx]
        ax.set_facecolor('#FBFBFC')
        ax.grid(True, linestyle='--', alpha=0.45, color='#CBD5E1')

        draw_rve_guides(ax, entry, draw_ghosts=True, ghost_alpha=0.25)

        pts = entry['points']
        zs = np.array([p['z'] for p in pts])
        ys = np.array([p['y'] for p in pts])
        vals = np.array([p[mode] for p in pts])

        last_sc = ax.scatter(zs, ys, c=vals, cmap=cmap, norm=norm, s=18,
                             edgecolor='#1E293B', linewidth=0.35, zorder=5)

        vmax_pt = vals.max()
        vmin_pt = vals.min()

        # Title + debond badge for the 4 Camarena-critical models
        is_deb = entry['debond_MPa'] > 0
        t_col = '#922B21' if is_deb else '#0F172A'
        if mode == 'tn':
            stat_txt = f"max {vmax_pt:+.1f} / min {vmin_pt:+.1f} MPa"
        else:
            stat_txt = f"max {vmax_pt:.1f} / min {vmin_pt:.1f} MPa"

        deb_tag = f" [Deb: {entry['debond_MPa']:.0f}]" if is_deb else ""
        ax.set_title(f"#{mid} {entry['name']} ($\\lambda={entry['ar']:.2f}$){deb_tag}\n{stat_txt}",
                     fontsize=8.2, fontweight='bold', color=t_col, pad=4)

        ax.set_xlim([-8.7, 8.7])
        ax.set_ylim([-8.7, 8.7])
        ax.set_aspect('equal')
        ax.set_xticks([-6, 0, 6])
        ax.set_yticks([-6, 0, 6])
        ax.tick_params(labelsize=7.5)
        if r_idx == 2:
            ax.set_xlabel(r'$Z_{\mathrm{loc}}\ [\mu\mathrm{m}]$', fontsize=8.5, fontweight='bold')
        if c_idx == 0:
            ax.set_ylabel(r'$Y_{\mathrm{loc}}\ [\mu\mathrm{m}]$', fontsize=8.5, fontweight='bold')

    cbar_ax = fig.add_axes([0.922, 0.08, 0.016, 0.78])
    cbar = fig.colorbar(last_sc, cax=cbar_ax)
    cbar.set_label(cb_label, fontsize=11.0, fontweight='bold', labelpad=10)
    cbar.ax.tick_params(labelsize=9.5)

    fig.suptitle(suptitle, fontsize=13.5, fontweight='bold', y=0.96, color='#0F172A')

    out_path = os.path.join(SCRIPT_DIR, out_name)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print("[SAVED] %s" % out_path)

    artifact_dir = r"C:\Users\reneh\.gemini\antigravity\brain\02c73bc4-8630-4b51-b3d8-724434f2bce2"
    if os.path.exists(artifact_dir):
        shutil.copy2(out_path, os.path.join(artifact_dir, out_name))


def plot_debonding_detail_2x2(db, mode):
    """Detailed 2x2 comparison of the 4 models reaching Camarena QUADS initiation:
       #09 Square (at peak) and the 3 pre-peak Config Y models (#16, #17, #18)."""
    targets = [
        ('09', '(a) #09 Square (Threshold: 1169.6 MPa, 99.9% of Peak)'),
        ('16', '(b) #16 Gap 0.720 Y (Pre-Peak Onset: 1095.4 MPa, 87.8%)'),
        ('17', '(c) #17 Gap 0.534 Y (Pre-Peak Onset: 997.8 MPa, 79.5%)'),
        ('18', '(d) #18 Gap 0.350 Y (Pre-Peak Onset: 892.7 MPa, 70.3%)'),
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 11.8), dpi=300)
    fig.subplots_adjust(left=0.07, right=0.875, top=0.855, bottom=0.06, hspace=0.30, wspace=0.18)

    if mode == 'tn':
        cmap = plt.cm.coolwarm
        vmin, vmax = -150.0, 150.0
        cb_label = r'Interface Normal Traction $t_n$ [MPa]  (Red: Peeling Tension, Blue: Direct Compression)'
        suptitle = 'Figure 13: Detailed Normal Traction ($t_n$) Maps for Predicted Debonding Geometries\nSquare Threshold (#09) & The 3 Pre-Peak Config Y Models (#16–#18, Peak Load Midspan)'
        out_name = 'Fig13_Spatial_Normal_Traction_Debonding_Models.png'
    else:
        cmap = plt.cm.YlOrRd
        vmin, vmax = 0.0, 48.0
        cb_label = r'Interface Resultant Shear Traction $\tau_s$ [MPa]  (Camarena $S_{\mathrm{int}} = 85.0\ \mathrm{MPa}$)'
        suptitle = 'Figure 15: Detailed Shear Traction ($\\tau_s$) Maps for Predicted Debonding Geometries\nSquare Threshold (#09) & The 3 Pre-Peak Config Y Models (#16–#18, Peak Load Midspan)'
        out_name = 'Fig15_Spatial_Shear_Traction_Debonding_Models.png'

    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    last_sc = None

    for idx_t, (mid, ptitle) in enumerate(targets):
        entry = db[mid]
        ax = axes[idx_t // 2, idx_t % 2]
        ax.set_facecolor('#FBFBFC')
        ax.grid(True, linestyle='--', alpha=0.5, color='#CBD5E1')

        draw_rve_guides(ax, entry, draw_ghosts=True, ghost_alpha=0.35)

        pts = entry['points']
        zs = np.array([p['z'] for p in pts])
        ys = np.array([p['y'] for p in pts])
        vals = np.array([p[mode] for p in pts])

        last_sc = ax.scatter(zs, ys, c=vals, cmap=cmap, norm=norm, s=56,
                             edgecolor='#1E293B', linewidth=0.55, zorder=5)

        i_max = int(np.argmax(vals))
        i_min = int(np.argmin(vals))

        # Place clean callout arrows for global max and min
        z_hi, y_hi = smart_offset(zs[i_max], ys[i_max], entry, prefer_top=True)
        z_lo, y_lo = smart_offset(zs[i_min], ys[i_min], entry, prefer_top=False)
        # Ensure min & max text labels don't sit on top of each other
        if math.hypot(z_hi - z_lo, y_hi - y_lo) < 3.0:
            y_lo = -y_hi if abs(y_hi) > 3.0 else y_lo - 3.5

        if mode == 'tn':
            hi_lbl = f"+{vals[i_max]:.1f} MPa\n(Peak Peeling)"
            lo_lbl = f"{vals[i_min]:.1f} MPa\n(Compression)"
            hi_col, lo_col = '#922B21', '#1A5276'
            hi_bg, lo_bg = '#FDEDEC', '#EBF5FB'
        else:
            hi_lbl = f"Max: {vals[i_max]:.1f} MPa"
            lo_lbl = f"Min: {vals[i_min]:.1f} MPa"
            hi_col, lo_col = '#7E2F00', '#334155'
            hi_bg, lo_bg = '#FEF5E7', '#F1F5F9'

        ax.annotate(hi_lbl, xy=(zs[i_max], ys[i_max]), xytext=(z_hi, y_hi),
                    arrowprops=dict(arrowstyle='->', color=hi_col, lw=1.3),
                    ha='center', va='center', fontsize=8.4, fontweight='bold', color=hi_col,
                    bbox=dict(boxstyle='round,pad=0.22', facecolor=hi_bg, edgecolor=hi_col, lw=0.9), zorder=10)

        ax.annotate(lo_lbl, xy=(zs[i_min], ys[i_min]), xytext=(z_lo, y_lo),
                    arrowprops=dict(arrowstyle='->', color=lo_col, lw=1.3),
                    ha='center', va='center', fontsize=8.4, fontweight='bold', color=lo_col,
                    bbox=dict(boxstyle='round,pad=0.22', facecolor=lo_bg, edgecolor=lo_col, lw=0.9), zorder=10)

        sub = f"$g_Y = {entry['gy']:.3f}\\ \\mu$m | $g_Z = {entry['gz']:.3f}\\ \\mu$m | $\\sigma_{{\\mathrm{{peak}}}} = {entry['peak_stress_MPa']:.1f}$ MPa"
        ax.set_title(f"{ptitle}\n{sub}", fontsize=10.3, fontweight='bold', pad=8)
        ax.set_xlabel(r'Horizontal Transverse Axis $Z_{\mathrm{loc}}\ [\mu\mathrm{m}]$', fontsize=9.8, fontweight='bold')
        ax.set_ylabel(r'Kinking-Plane Vertical Axis $Y_{\mathrm{loc}}\ [\mu\mathrm{m}]$', fontsize=9.8, fontweight='bold')
        ax.set_xlim([-8.7, 8.7])
        ax.set_ylim([-8.7, 8.7])
        ax.set_aspect('equal')
        ax.set_xticks([-8, -4, 0, 4, 8])
        ax.set_yticks([-8, -4, 0, 4, 8])
        ax.tick_params(labelsize=9.0)

    cbar_ax = fig.add_axes([0.895, 0.08, 0.022, 0.78])
    cbar = fig.colorbar(last_sc, cax=cbar_ax)
    cbar.set_label(cb_label, fontsize=10.8, fontweight='bold', labelpad=10)
    cbar.ax.tick_params(labelsize=9.5)

    fig.suptitle(suptitle, fontsize=12.6, fontweight='bold', y=0.96, color='#0F172A')

    out_path = os.path.join(SCRIPT_DIR, out_name)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print("[SAVED] %s" % out_path)

    artifact_dir = r"C:\Users\reneh\.gemini\antigravity\brain\02c73bc4-8630-4b51-b3d8-724434f2bce2"
    if os.path.exists(artifact_dir):
        shutil.copy2(out_path, os.path.join(artifact_dir, out_name))


def main():
    with open(JSON_PATH, 'r') as f:
        db = json.load(f)

    plot_all18_grid(db, 'tn')
    plot_debonding_detail_2x2(db, 'tn')
    plot_all18_grid(db, 'ts')
    plot_debonding_detail_2x2(db, 'ts')


if __name__ == '__main__':
    main()
