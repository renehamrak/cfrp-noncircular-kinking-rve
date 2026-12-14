"""
cost_analysis_thesis_shapes.py

Dedicated Cost & Cost-Specific Performance Analysis for the THREE fiber shapes
solved in the Master Thesis:
1. Circular Fiber (Baseline, d = 7.2 um)
2. Trilobal Fiber (k=3, S=3.0, R=1.0, n=5.0, h=1.348 um; Ennis et al. 2022 Table 2)
3. Triangular Fiber (Equilateral with corner_r = 1.0 um)

Diffusion Thickness & Cost Model Reference:
Ennis, Perez, Norris (2022), "Identification of the optimal carbon fiber shape
for cost-specific compressive performance", Materials Today Communications 33 (2022) 104298.

Diffusion thickness d_diff is evaluated strictly via the Ennis et al. (2022) Fig. 1
symmetry-axis minimax method:
    d_diff = max_{p in symmetry axes} ( min_{q in boundary} ||p - q|| )
which finds the largest inscribed circle anywhere inside the cross-section
(checking both central hubs and outer lobe bulbs).
"""

import os
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Circle

R_CIRC = 3.6  # um
AREA_TARGET = math.pi * (R_CIRC ** 2)  # 40.71504 um^2
Y_CHEM = 0.48  # Chemical yield of PAN precursor
OUTPUT_DIR = os.path.dirname(os.path.abspath(__file__))


# -------------------------------------------------------------------------
# 1. GEOMETRY GENERATORS FOR THE THREE THESIS SHAPES
# -------------------------------------------------------------------------

def get_circular_coords(steps=3600):
    t = np.linspace(0, 2 * np.pi, steps, endpoint=False)
    return np.column_stack((R_CIRC * np.cos(t), R_CIRC * np.sin(t)))


def get_trilobal_coords(steps=3600):
    h = 1.348  # Exact Ennis et al. (2022) Table 2 parameter
    S = 3.0
    R = 1.0
    n_p = 5.0
    k = 3.0
    t = np.linspace(0, 2 * np.pi, steps, endpoint=False)
    c = np.cos(k * t / 4.0)
    s = np.sin(k * t / 4.0)
    r = h * (1.0 + S * ((c ** 2) ** n_p + R * (s ** 2) ** n_p))
    return np.column_stack((r * np.cos(t), r * np.sin(t)))


def get_triangular_coords(arc_steps=400, edge_steps=400):
    """Equal-area rounded equilateral triangle (corner_r = 1.0 um) with densely
    discretized corner arcs AND flat sides for accurate boundary distance queries."""
    corner_r = 1.0
    c1 = math.sqrt(3.0) / 4.0
    c2 = 3.0 * corner_r
    c3 = math.pi * (corner_r ** 2) - AREA_TARGET
    a_inner = (-c2 + math.sqrt(c2 ** 2 - 4 * c1 * c3)) / (2 * c1)
    R_i = a_inner / math.sqrt(3.0)

    pts_x, pts_y = [], []
    for k_idx in range(3):
        phi_k = k_idx * 2.0 * math.pi / 3.0
        vk_x = R_i * math.cos(phi_k)
        vk_y = R_i * math.sin(phi_k)
        # Corner arc
        alphas = np.linspace(phi_k - math.pi / 3.0, phi_k + math.pi / 3.0, arc_steps, endpoint=False)
        pts_x.extend(vk_x + corner_r * np.cos(alphas))
        pts_y.extend(vk_y + corner_r * np.sin(alphas))
        # Flat edge connecting this arc end to next arc start
        next_phi = (k_idx + 1) * 2.0 * math.pi / 3.0
        nx_x = R_i * math.cos(next_phi)
        nx_y = R_i * math.sin(next_phi)
        p1x = vk_x + corner_r * math.cos(phi_k + math.pi / 3.0)
        p1y = vk_y + corner_r * math.sin(phi_k + math.pi / 3.0)
        p2x = nx_x + corner_r * math.cos(next_phi - math.pi / 3.0)
        p2y = nx_y + corner_r * math.sin(next_phi - math.pi / 3.0)
        ts = np.linspace(0.0, 1.0, edge_steps, endpoint=False)
        pts_x.extend(p1x + ts * (p2x - p1x))
        pts_y.extend(p1y + ts * (p2y - p1y))

    return np.column_stack((pts_x, pts_y)), a_inner, R_i


# -------------------------------------------------------------------------
# 2. EXACT ENNIS ET AL. (2022) FIG. 1 SYMMETRY-AXIS DIFFUSION THICKNESS
# -------------------------------------------------------------------------

def polygon_area_and_inertia(poly):
    """Exact shoelace area, perimeter, and centroidal second moment of area (I_xx)."""
    x = poly[:, 0]
    y = poly[:, 1]
    x_next = np.roll(x, -1)
    y_next = np.roll(y, -1)
    cross = x * y_next - x_next * y
    area = 0.5 * abs(float(np.sum(cross)))
    perim = float(np.sum(np.hypot(x_next - x, y_next - y)))
    I_xx = abs(float(np.sum(cross * (y ** 2 + y * y_next + y_next ** 2)))) / 12.0
    I_yy = abs(float(np.sum(cross * (x ** 2 + x * x_next + x_next ** 2)))) / 12.0
    return area, perim, 0.5 * (I_xx + I_yy)


def _ray_boundary_radius(poly, angle_rad):
    """Find where a ray from the origin at angle_rad intersects the closed polygon."""
    dx, dy = math.cos(angle_rad), math.sin(angle_rad)
    p1 = poly
    p2 = np.roll(poly, -1, axis=0)
    e = p2 - p1
    # Solve t * [dx, dy] = p1 + u * e  =>  cross([dx,dy], e) * u = cross(p1, [dx,dy])
    denom = dx * e[:, 1] - dy * e[:, 0]
    valid = np.abs(denom) > 1e-12
    u = (p1[valid, 0] * dy - p1[valid, 1] * dx) / (-denom[valid])
    t = (p1[valid, 0] * e[valid, 1] - p1[valid, 1] * e[valid, 0]) / denom[valid]
    hits = t[(u >= -1e-9) & (u <= 1.0 + 1e-9) & (t > 1e-9)]
    return float(np.min(hits)) if len(hits) > 0 else 0.0


def compute_diffusion_thickness_ennis2022(poly, sym_angles, n_samples=1500):
    """
    Implements the exact Ennis et al. (2022) Fig. 1 minimax algorithm:
    For each symmetry axis ray from the origin to the outer boundary, sample interior
    points p(r), compute D_min(r) = min_{q in boundary} ||p(r) - q||, and take the
    global maximum across all sampled points on the axes of symmetry.

    Also identifies any distinct secondary local maxima (e.g., outer lobe bulbs)
    for diagnostic verification and visualization.
    """
    bx, by = poly[:, 0], poly[:, 1]
    global_max_d = -1.0
    global_center = (0.0, 0.0)
    axis_profiles = {}
    secondary_peaks = []

    for ang in sym_angles:
        r_max = _ray_boundary_radius(poly, ang)
        rs = np.linspace(0.0, r_max, n_samples)
        cx, cy = math.cos(ang), math.sin(ang)
        xs = rs * cx
        ys = rs * cy
        d_mins = np.empty(n_samples)
        for i in range(n_samples):
            d_mins[i] = float(np.hypot(bx - xs[i], by - ys[i]).min())

        axis_profiles[ang] = (rs, d_mins)
        idx = int(np.argmax(d_mins))
        if d_mins[idx] > global_max_d:
            global_max_d = float(d_mins[idx])
            global_center = (float(xs[idx]), float(ys[idx]))

        # Detect interior local maxima strictly away from origin (r > 0.25 * r_max)
        for i in range(1, n_samples - 1):
            if rs[i] > 0.25 * r_max and d_mins[i] > d_mins[i - 1] and d_mins[i] >= d_mins[i + 1]:
                secondary_peaks.append({
                    'angle': ang,
                    'r': float(rs[i]),
                    'center': (float(xs[i]), float(ys[i])),
                    'd_min': float(d_mins[i]),
                })

    return {
        'd_diff': global_max_d,
        'center': global_center,
        'secondary_peaks': secondary_peaks,
        'axis_profiles': axis_profiles,
    }


# -------------------------------------------------------------------------
# 3. COST MODEL CALCULATIONS (Ennis et al. 2022)
# -------------------------------------------------------------------------

def calc_cost_metrics(d_diff):
    d_pre = d_diff / math.sqrt(Y_CHEM)
    t_oxid = 90.0 * math.pow((2.0 * d_pre / 10.4), 1.5)
    cost = -5.4e-5 * (t_oxid ** 2) + 0.098 * t_oxid + 9.6
    return d_pre, t_oxid, cost


def run_cost_analysis():
    # 1. Circular
    poly_circ = get_circular_coords()
    diff_circ = compute_diffusion_thickness_ennis2022(poly_circ, [0.0])
    d_diff_circ = diff_circ['d_diff']
    d_pre_circ, t_ox_circ, cost_circ = calc_cost_metrics(d_diff_circ)
    A_circ, p_circ, I_circ = polygon_area_and_inertia(poly_circ)
    sigma_c_circ = 1462.4  # MPa (from thesis FEM at Phi = 0.5 deg)
    cscs_circ = sigma_c_circ / cost_circ

    # 2. Triangular (3-fold symmetry: vertex rays at 0, 2pi/3, 4pi/3 and flat-normal rays at pi/3, pi, 5pi/3)
    poly_tri, a_in, R_i = get_triangular_coords()
    tri_sym_angles = [k * math.pi / 3.0 for k in range(6)]
    diff_tri = compute_diffusion_thickness_ennis2022(poly_tri, tri_sym_angles)
    d_diff_tri = diff_tri['d_diff']
    d_pre_tri, t_ox_tri, cost_tri = calc_cost_metrics(d_diff_tri)
    A_tri, p_tri, I_tri = polygon_area_and_inertia(poly_tri)
    sigma_c_tri = 1585.0  # MPa
    cscs_tri = sigma_c_tri / cost_tri

    # 3. Trilobal (3-fold symmetry: lobe axes at 0, 2pi/3, 4pi/3 and valley axes at pi/3, pi, 5pi/3)
    poly_tril = get_trilobal_coords()
    tril_lobe_angles = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    tril_valley_angles = [math.pi / 3.0, math.pi, 5.0 * math.pi / 3.0]
    diff_tril = compute_diffusion_thickness_ennis2022(poly_tril, tril_lobe_angles + tril_valley_angles)
    d_diff_tril = diff_tril['d_diff']
    d_pre_tril, t_ox_tril, cost_tril = calc_cost_metrics(d_diff_tril)
    A_tril, p_tril, I_tril = polygon_area_and_inertia(poly_tril)
    sigma_c_tril = 1744.4  # MPa (Z-orientation, Phi = 0.5 deg)
    cscs_tril = sigma_c_tril / cost_tril

    # Extract lobe-bulb secondary peaks along the 3 lobe symmetry axes
    lobe_peaks = [pk for pk in diff_tril['secondary_peaks'] if any(abs(pk['angle'] - a) < 1e-6 for a in tril_lobe_angles)]
    d_lobe_bulb = lobe_peaks[0]['d_min'] if lobe_peaks else 0.0
    r_lobe_bulb = lobe_peaks[0]['r'] if lobe_peaks else 0.0

    # Print summary table
    print("=========================================================================================")
    print(" SUMMARY OF THESIS FIBER PRODUCTION COSTS & COST-SPECIFIC COMPRESSIVE PERFORMANCE")
    print(" Diffusion Thickness Method: Exact Ennis et al. (2022) Fig. 1 Symmetry-Axis Minimax")
    print("=========================================================================================")
    print(f"1. CIRCULAR FIBER (A={A_circ:.2f} um^2, P={p_circ:.2f} um, I={I_circ:.1f} um^4):")
    print(f"   Controlling d_diff = {d_diff_circ:.4f} um at {diff_circ['center']} | d_pre = {d_pre_circ:.3f} um")
    print(f"   Oxidation Time t_oxid = {t_ox_circ:.2f} min | Cost = ${cost_circ:.2f}/kg (Baseline)")
    print(f"   Compressive Strength = {sigma_c_circ:.1f} MPa | CSCS = {cscs_circ:.1f} MPa/(USD/kg)")
    print("-----------------------------------------------------------------------------------------")
    print(f"2. TRIANGULAR FIBER (A={A_tri:.2f} um^2, P={p_tri:.2f} um, I={I_tri:.1f} um^4):")
    print(f"   Controlling d_diff = {d_diff_tri:.4f} um at {diff_tri['center']} | d_pre = {d_pre_tri:.3f} um")
    print(f"   Oxidation Time t_oxid = {t_ox_tri:.2f} min (-{100*(1-t_ox_tri/t_ox_circ):.1f}%) | Cost = ${cost_tri:.2f}/kg (-{100*(1-cost_tri/cost_circ):.1f}%)")
    print(f"   Compressive Strength = {sigma_c_tri:.1f} MPa (+{100*(sigma_c_tri/sigma_c_circ-1):.1f}%) | CSCS = {cscs_tri:.1f} MPa/(USD/kg) (+{100*(cscs_tri/cscs_circ-1):.1f}%)")
    print("-----------------------------------------------------------------------------------------")
    print(f"3. TRILOBAL FIBER (A={A_tril:.2f} um^2, P={p_tril:.2f} um, I={I_tril:.1f} um^4):")
    print(f"   Controlling d_diff = {d_diff_tril:.4f} um (core hub) | Secondary lobe bulbs = {d_lobe_bulb:.4f} um (at r={r_lobe_bulb:.2f} um)")
    print(f"   Precursor d_pre = {d_pre_tril:.3f} um | Oxidation Time t_oxid = {t_ox_tril:.2f} min (-{100*(1-t_ox_tril/t_ox_circ):.1f}%)")
    print(f"   Cost = ${cost_tril:.2f}/kg (-{100*(1-cost_tril/cost_circ):.1f}%)")
    print(f"   Compressive Strength = {sigma_c_tril:.1f} MPa (+{100*(sigma_c_tril/sigma_c_circ-1):.1f}%) | CSCS = {cscs_tril:.1f} MPa/(USD/kg) (+{100*(cscs_tril/cscs_circ-1):.1f}%)")
    print("=========================================================================================")

    # -------------------------------------------------------------------------
    # 4. PLOTTING
    # -------------------------------------------------------------------------
    fig = plt.figure(figsize=(16, 12.0), facecolor='white')
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1], hspace=0.33, wspace=0.25,
                           top=0.84, bottom=0.07, left=0.07, right=0.95)

    ax_geom = fig.add_subplot(gs[0, 0])
    ax_time = fig.add_subplot(gs[0, 1])
    ax_cost = fig.add_subplot(gs[1, 0])
    ax_cscs = fig.add_subplot(gs[1, 1])

    fig.suptitle(
        "Cost Analysis of Master Thesis Fiber Geometries (Circular, Triangular, Trilobal)\n"
        r"Ennis et al. (2022) Symmetry-Axis Minimax Diffusion & Oxidation Cost Model ($A_{\mathrm{fib}} = 40.72\,\mu\mathrm{m}^2$)",
        fontsize=13.5, fontweight='bold', y=0.94
    )

    # --- PANEL 1: CROSS-SECTIONAL PROFILES WITH ENNIS FIG. 1 MINIMAX CIRCLES ---
    ax_geom.add_patch(MplPolygon(poly_tril, closed=True, facecolor='#d62728', alpha=0.20, edgecolor='#b71c1c', lw=2.0, label='Trilobal ($S=3, n=5$)'))
    ax_geom.add_patch(MplPolygon(poly_tri, closed=True, facecolor='#2ca02c', alpha=0.24, edgecolor='#1b5e20', lw=2.0, label='Triangular ($r_c=1.0\\,\\mu\\mathrm{m}$)'))
    ax_geom.add_patch(MplPolygon(poly_circ, closed=True, facecolor='#1f77b4', alpha=0.16, edgecolor='#0d47a1', lw=1.8, linestyle='--', label='Circular Baseline ($r=3.6\\,\\mu\\mathrm{m}$)'))

    # Draw faint symmetry axes for Trilobal to illustrate Ennis Fig. 1 sampling axes
    for ang in tril_lobe_angles:
        rmax_a = _ray_boundary_radius(poly_tril, ang)
        ax_geom.plot([0, rmax_a * math.cos(ang)], [0, rmax_a * math.sin(ang)],
                     color='#b71c1c', linestyle='-.', lw=0.9, alpha=0.45)

    # Controlling maximum inscribed circles (Ennis Fig. 1 global minimax)
    ax_geom.add_patch(Circle(diff_circ['center'], d_diff_circ, fill=False, edgecolor='#0d47a1', linestyle=':', lw=1.8))
    ax_geom.add_patch(Circle(diff_tri['center'], d_diff_tri, fill=False, edgecolor='#1b5e20', linestyle=':', lw=1.8))
    ax_geom.add_patch(Circle(diff_tril['center'], d_diff_tril, fill=False, edgecolor='#b71c1c', linestyle='--', lw=1.8))

    # Secondary lobe-bulb inscribed circles checked along the 3 trilobal symmetry axes
    for pk in lobe_peaks:
        ax_geom.add_patch(Circle(pk['center'], pk['d_min'], fill=False, edgecolor='#e53935', linestyle=':', lw=1.4, alpha=0.9))
        ax_geom.plot(pk['center'][0], pk['center'][1], marker='o', markersize=3.5, color='#b71c1c')
    ax_geom.plot(0, 0, marker='o', markersize=3.5, color='#212121')

    # Clean non-overlapping annotations
    ax_geom.annotate(f"Circ: $d_{{\\mathrm{{diff}}}} = {d_diff_circ:.2f}\\,\\mu\\mathrm{{m}}$",
                     xy=(2.20, 2.85), xytext=(1.55, 5.15),
                     arrowprops=dict(arrowstyle='->', color='#0d47a1', lw=1.4),
                     fontsize=8.4, fontweight='bold', color='#0d47a1',
                     bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='none', alpha=0.85))
    ax_geom.annotate(f"Tria: $d_{{\\mathrm{{diff}}}} = {d_diff_tri:.2f}\\,\\mu\\mathrm{{m}}$",
                     xy=(-0.6, -2.80), xytext=(-5.9, -5.45),
                     arrowprops=dict(arrowstyle='->', color='#1b5e20', lw=1.4),
                     fontsize=8.4, fontweight='bold', color='#1b5e20')
    ax_geom.annotate(f"Tril core: $d_{{\\mathrm{{diff}}}} = {d_diff_tril:.2f}\\,\\mu\\mathrm{{m}}$",
                     xy=(1.35, 0.85), xytext=(1.95, 2.55),
                     arrowprops=dict(arrowstyle='->', color='#b71c1c', lw=1.4),
                     fontsize=8.2, fontweight='bold', color='#b71c1c',
                     bbox=dict(boxstyle='round,pad=0.18', facecolor='white', edgecolor='none', alpha=0.85))
    ax_geom.annotate(f"Lobe bulb: ${d_lobe_bulb:.2f}\\,\\mu\\mathrm{{m}}$\n(checked along axis)",
                     xy=(r_lobe_bulb + 0.5, -1.2), xytext=(1.35, -5.45),
                     arrowprops=dict(arrowstyle='->', color='#e53935', lw=1.3),
                     fontsize=8.2, color='#b71c1c')

    ax_geom.set_aspect('equal')
    ax_geom.set_xlim(-6.2, 6.7)
    ax_geom.set_ylim(-6.2, 6.2)
    ax_geom.grid(True, linestyle=':', alpha=0.6)
    ax_geom.set_title(
        r"(a) Cross-Sections & Ennis Fig. 1 Diffusion Thickness $d_{\mathrm{diff}}$" + "\n"
        r"Symmetry-Axis Minimax: Core ($1.60\,\mu\mathrm{m}$) vs. Lobe Bulbs ($1.59\,\mu\mathrm{m}$)",
        fontsize=11.0, fontweight='bold'
    )
    ax_geom.set_xlabel(r"$x\,[\mu\mathrm{m}]$")
    ax_geom.set_ylabel(r"$y\,[\mu\mathrm{m}]$")
    ax_geom.legend(loc='upper left', fontsize=8.3, framealpha=0.9)

    # --- PANEL 2: PRECURSOR DIFFUSION & OXIDATION RESIDENCE TIME ---
    shapes_labels = ['Circular\nBaseline', 'Triangular\nFiber', 'Trilobal\nFiber']
    colors = ['#1f77b4', '#2ca02c', '#d62728']
    t_ox_vals = [t_ox_circ, t_ox_tri, t_ox_tril]
    d_pre_vals = [d_pre_circ, d_pre_tri, d_pre_tril]

    x_bar = np.arange(len(shapes_labels))
    width = 0.38

    bars1 = ax_time.bar(x_bar - width / 2, d_pre_vals, width, color='#90caf9', edgecolor='#1565c0', lw=1.5, label=r'Precursor Thickness $d_{\mathrm{pre}}\,[\mu\mathrm{m}]$')
    ax_time_t = ax_time.twinx()
    bars2 = ax_time_t.bar(x_bar + width / 2, t_ox_vals, width, color=colors, edgecolor='black', lw=1.5, label=r'Oxidation Time $t_{\mathrm{oxid}}$ [min]')

    ax_time.set_ylabel(r"Precursor Diffusion Thickness $d_{\mathrm{pre}}\,[\mu\mathrm{m}]$", fontsize=10.5, color='#1565c0')
    ax_time_t.set_ylabel(r"Required Oxidation Time $t_{\mathrm{oxid}}$ [minutes]", fontsize=10.5, color='#b71c1c')
    ax_time.set_xticks(x_bar)
    ax_time.set_xticklabels(shapes_labels, fontsize=10, fontweight='bold')
    ax_time.set_title(r"(b) Precursor Thickness & Required Oxidation Time ($t_{\mathrm{oxid}} \propto d_{\mathrm{pre}}^{1.5}$)", fontsize=11.2, fontweight='bold')
    ax_time.grid(True, linestyle=':', alpha=0.5, axis='y')

    for b in bars1:
        h_val = b.get_height()
        ax_time.text(b.get_x() + b.get_width() / 2., h_val + 0.1, f"{h_val:.2f} $\\mu\\mathrm{{m}}$", ha='center', va='bottom', fontsize=9.0, color='#1565c0')
    for b, t_v in zip(bars2, t_ox_vals):
        pct_diff = 100 * (t_v / t_ox_circ - 1.0)
        lbl_diff = f" ({pct_diff:.0f}%)" if abs(pct_diff) > 0.1 else ""
        ax_time_t.text(b.get_x() + b.get_width() / 2., t_v + 1.8, f"{t_v:.1f} min{lbl_diff}", ha='center', va='bottom', fontsize=9.0, fontweight='bold')

    ax_time.set_ylim(0, 6.2)
    ax_time_t.set_ylim(0, 110)

    # --- PANEL 3: PRODUCTION COST PER KG & SAVINGS ---
    cost_vals = [cost_circ, cost_tri, cost_tril]
    bars_cost = ax_cost.bar(x_bar, cost_vals, width=0.48, color=colors, edgecolor='black', lw=1.6)

    ax_cost.axhline(cost_circ, color='gray', linestyle='--', lw=1.5)
    ax_cost.set_ylabel("Carbon Fiber Production Cost $C_s$ [USD / kg]", fontsize=10.5)
    ax_cost.set_xticks(x_bar)
    ax_cost.set_xticklabels(shapes_labels, fontsize=10, fontweight='bold')
    ax_cost.set_title(r"(c) Production Cost $C_s$ (Ennis et al. Eq. 9)", fontsize=11.2, fontweight='bold')
    ax_cost.set_ylim(0, 22.5)
    ax_cost.grid(True, linestyle=':', alpha=0.6, axis='y')

    for b, c_v in zip(bars_cost, cost_vals):
        saving = 100 * (1.0 - c_v / cost_circ)
        save_lbl = f"\n(-{saving:.1f}%)" if saving > 0.1 else ""
        ax_cost.text(b.get_x() + b.get_width() / 2., c_v + 0.4, f"${c_v:.2f}/kg{save_lbl}", ha='center', va='bottom', fontsize=10.0, fontweight='bold')

    # --- PANEL 4: COST-SPECIFIC COMPRESSIVE PERFORMANCE (CSCS) ---
    cscs_vals = [cscs_circ, cscs_tri, cscs_tril]
    bars_cscs = ax_cscs.bar(x_bar, cscs_vals, width=0.48, color=colors, edgecolor='black', lw=1.6)

    ax_cscs.set_ylabel(r"Cost-Specific Compressive Strength $\sigma_c / C_s$ [MPa / (USD/kg)]", fontsize=10.5)
    ax_cscs.set_xticks(x_bar)
    ax_cscs.set_xticklabels(shapes_labels, fontsize=10, fontweight='bold')
    ax_cscs.set_title(r"(d) Cost-Specific Compressive Strength ($\sigma_c / C_s$)", fontsize=11.2, fontweight='bold')
    ax_cscs.set_ylim(0, 175.0)
    ax_cscs.grid(True, linestyle=':', alpha=0.6, axis='y')

    for b, val in zip(bars_cscs, cscs_vals):
        gain = 100 * (val / cscs_circ - 1.0)
        gain_lbl = f"\n(+{gain:.1f}%)" if gain > 0.1 else ""
        ax_cscs.text(b.get_x() + b.get_width() / 2., val + 3.0, f"{val:.1f}{gain_lbl}", ha='center', va='bottom', fontsize=10.0, fontweight='bold')

    save_path = os.path.join(OUTPUT_DIR, "Fig8_Cost_Analysis_Thesis_Shapes.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Saved: {save_path}")


if __name__ == '__main__':
    run_cost_analysis()
