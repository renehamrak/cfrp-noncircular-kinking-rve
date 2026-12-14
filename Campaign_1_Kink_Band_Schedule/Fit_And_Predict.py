import os
import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

print("==================================================================")
print("  KINK-BAND ANGLE STUDY REV 3: POLYNOMIAL FITTING & PREDICTIONS   ")
print("==================================================================")

# --- 1. Load / Define the Optimal FE Failure Data ---
# Extracted from Kink_Band_Angle_Study_rev2 Master Results
data = [
    {'phi': 0.5, 'beta': 16.0, 'stress': 0.42556},
    {'phi': 1.0, 'beta': 7.0,  'stress': 0.33887},
    {'phi': 1.5, 'beta': 7.0,  'stress': 0.27677},
    {'phi': 2.0, 'beta': 6.0,  'stress': 0.23108},
    {'phi': 2.5, 'beta': 6.0,  'stress': 0.19873},
    {'phi': 3.0, 'beta': 6.0,  'stress': 0.17405},
    {'phi': 5.0, 'beta': 7.0,  'stress': 0.12263},
    {'phi': 10.0, 'beta': 12.0, 'stress': 0.06691},
]

df_opt = pd.DataFrame(data)
df_opt.to_csv('Optimal_Kink_Band_Data.csv', index=False)
print("Saved baseline FE optimal dataset to 'Optimal_Kink_Band_Data.csv'.")

phi_arr = df_opt['phi'].values
beta_arr = df_opt['beta'].values
stress_arr = df_opt['stress'].values

# Helper for R2 and RMSE
def compute_metrics(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred)**2)
    ss_tot = np.sum((y_true - np.mean(y_true))**2)
    r2 = 1.0 - (ss_res / ss_tot)
    rmse = np.sqrt(np.mean((y_true - y_pred)**2))
    return r2, rmse

# --- 2. Stress Models ---
# A. Direct Quadratic
poly_s2 = np.polyfit(phi_arr, stress_arr, 2)
pred_s2_train = np.polyval(poly_s2, phi_arr)
r2_s2, rmse_s2 = compute_metrics(stress_arr, pred_s2_train)

# B. Direct Cubic
poly_s3 = np.polyfit(phi_arr, stress_arr, 3)
pred_s3_train = np.polyval(poly_s3, phi_arr)
r2_s3, rmse_s3 = compute_metrics(stress_arr, pred_s3_train)

# C. Reciprocal Linear (Budiansky Form: 1/sigma = a*phi + b)
poly_inv1 = np.polyfit(phi_arr, 1.0 / stress_arr, 1)
pred_inv1_train = 1.0 / np.polyval(poly_inv1, phi_arr)
r2_inv1, rmse_inv1 = compute_metrics(stress_arr, pred_inv1_train)

# D. Reciprocal Quadratic (1/sigma = a*phi^2 + b*phi + c)
poly_inv2 = np.polyfit(phi_arr, 1.0 / stress_arr, 2)
pred_inv2_train = 1.0 / np.polyval(poly_inv2, phi_arr)
r2_inv2, rmse_inv2 = compute_metrics(stress_arr, pred_inv2_train)

print("\n--- Failure Stress Model Fits (-sigma_11 / G_12) ---")
print(f"1. Direct Quadratic:  R2 = {r2_s2:.4f}, RMSE = {rmse_s2:.5f}")
print(f"   sigma(phi) = {poly_s2[0]:.6f}*phi^2 + {poly_s2[1]:.6f}*phi + {poly_s2[2]:.6f}")
print(f"2. Direct Cubic:      R2 = {r2_s3:.4f}, RMSE = {rmse_s3:.5f}")
print(f"   sigma(phi) = {poly_s3[0]:.6f}*phi^3 + {poly_s3[1]:.6f}*phi^2 + {poly_s3[2]:.6f}*phi + {poly_s3[3]:.6f}")
print(f"3. Budiansky Form:    R2 = {r2_inv1:.5f}, RMSE = {rmse_inv1:.5f} [RECOMMENDED]")
print(f"   1/sigma = {poly_inv1[0]:.4f}*phi + {poly_inv1[1]:.4f}  =>  sigma = 1 / ({poly_inv1[0]:.4f}*phi + {poly_inv1[1]:.4f})")
print(f"4. Quadratic Inv:     R2 = {r2_inv2:.5f}, RMSE = {rmse_inv2:.5f}")

# --- 3. Beta Models ---
# A. Direct Quadratic
poly_b2 = np.polyfit(phi_arr, beta_arr, 2)
pred_b2_train = np.polyval(poly_b2, phi_arr)
r2_b2, rmse_b2 = compute_metrics(beta_arr, pred_b2_train)

# B. Direct Cubic
poly_b3 = np.polyfit(phi_arr, beta_arr, 3)
pred_b3_train = np.polyval(poly_b3, phi_arr)
r2_b3, rmse_b3 = compute_metrics(beta_arr, pred_b3_train)

# C. Laurent Rational Model: beta = A/phi + B*phi + C
X_laurent = np.column_stack([1.0 / phi_arr, phi_arr, np.ones_like(phi_arr)])
coeffs_laurent, _, _, _ = np.linalg.lstsq(X_laurent, beta_arr, rcond=None)
A_l, B_l, C_l = coeffs_laurent
pred_laurent_train = X_laurent @ coeffs_laurent
r2_laurent, rmse_laurent = compute_metrics(beta_arr, pred_laurent_train)
phi_min_beta = np.sqrt(A_l / B_l)
beta_min_val = 2.0 * np.sqrt(A_l * B_l) + C_l

print("\n--- Optimal Kink-Band Angle Fits (Beta* in deg) ---")
print(f"1. Direct Quadratic:  R2 = {r2_b2:.4f}, RMSE = {rmse_b2:.2f} deg")
print(f"   beta(phi) = {poly_b2[0]:.4f}*phi^2 + {poly_b2[1]:.4f}*phi + {poly_b2[2]:.4f}")
print(f"2. Direct Cubic:      R2 = {r2_b3:.4f}, RMSE = {rmse_b3:.2f} deg")
print(f"   beta(phi) = {poly_b3[0]:.4f}*phi^3 + {poly_b3[1]:.4f}*phi^2 + {poly_b3[2]:.4f}*phi + {poly_b3[3]:.4f}")
print(f"3. Laurent Rational:  R2 = {r2_laurent:.4f}, RMSE = {rmse_laurent:.2f} deg [RECOMMENDED]")
print(f"   beta(phi) = {A_l:.4f}/phi + {B_l:.4f}*phi + {C_l:.4f}")
print(f"   Reversal Vertex:   phi* = {phi_min_beta:.2f} deg  =>  beta*_min = {beta_min_val:.2f} deg")

# --- 4. Prediction Interface ---
def predict(phi_input, stress_model='budiansky', beta_model='laurent'):
    """
    Predict normalized critical stress and optimal kink band angle beta for arbitrary phi.
    """
    phi_val = np.asarray(phi_input, dtype=float)
    
    # Stress prediction
    if stress_model == 'budiansky':
        pred_stress = 1.0 / np.polyval(poly_inv1, phi_val)
    elif stress_model == 'cubic':
        pred_stress = np.polyval(poly_s3, phi_val)
    elif stress_model == 'quadratic':
        pred_stress = np.polyval(poly_s2, phi_val)
    else:
        raise ValueError(f"Unknown stress model: {stress_model}")
        
    # Beta prediction
    if beta_model == 'laurent':
        pred_beta = A_l / phi_val + B_l * phi_val + C_l
    elif beta_model == 'cubic':
        pred_beta = np.polyval(poly_b3, phi_val)
    elif beta_model == 'quadratic':
        pred_beta = np.polyval(poly_b2, phi_val)
    else:
        raise ValueError(f"Unknown beta model: {beta_model}")
        
    return pred_stress, pred_beta

# --- 5. Generate Predictions Table for Uncalculated Misalignments ---
query_phis = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]
pred_stresses, pred_betas = predict(query_phis, stress_model='budiansky', beta_model='laurent')
_, pred_betas_cubic = predict(query_phis, stress_model='budiansky', beta_model='cubic')
pred_stresses_poly, _ = predict(query_phis, stress_model='cubic', beta_model='laurent')

df_pred = pd.DataFrame({
    'Phi_deg': query_phis,
    'Calculated_FE': [p in phi_arr for p in query_phis],
    'Pred_Stress_Budiansky': np.round(pred_stresses, 5),
    'Pred_Stress_CubicPoly': np.round(pred_stresses_poly, 5),
    'Pred_Beta_Laurent_deg': np.round(pred_betas, 2),
    'Pred_Beta_CubicPoly_deg': np.round(pred_betas_cubic, 2)
})

df_pred.to_csv('Predicted_Kink_Band_Properties.csv', index=False)
print("\nExported complete predictions table to 'Predicted_Kink_Band_Properties.csv'.")

print("\n--- Predictions for Select Uncalculated Misalignments ---")
for idx, row in df_pred[~df_pred['Calculated_FE']].iterrows():
    print(f"Phi = {row['Phi_deg']:5.2f} deg  =>  Pred Stress = {row['Pred_Stress_Budiansky']:.4f} (-sigma11/G12),  Pred Beta* = {row['Pred_Beta_Laurent_deg']:5.2f} deg")

# --- 6. Publication-Quality Plots ---
# Extended prediction domain stretching to 15.5 degrees
dense_phi = np.linspace(0.4, 15.5, 400)
dense_stress_inv1, dense_beta_laurent = predict(dense_phi, 'budiansky', 'laurent')

# Calibration domain for polynomial comparison
dense_phi_poly = np.linspace(0.4, 10.5, 300)
dense_stress_s3, dense_beta_s3 = predict(dense_phi_poly, 'cubic', 'cubic')
dense_stress_s2, dense_beta_s2 = predict(dense_phi_poly, 'quadratic', 'quadratic')

# Uncalculated query points to highlight
uncalc_phis = np.array([0.75, 1.25, 3.5, 4.0, 6.0, 7.0, 8.0, 9.0, 11.0, 12.0, 13.0, 14.0, 15.0])
uncalc_s, uncalc_b = predict(uncalc_phis, 'budiansky', 'laurent')

# Target extrapolation at phi = 15.0 deg
s_15, b_15 = predict(15.0, 'budiansky', 'laurent')

# FIGURE 1: Stress Polynomial Fits & Predictions
plt.figure(figsize=(9, 6))
plt.plot(phi_arr, stress_arr, 'ko', markersize=9, zorder=5, label='FE Results (Calculated)')
plt.plot(uncalc_phis, uncalc_s, 'r^', markersize=8, zorder=5, label='Predicted (Uncalculated Models)')

plt.plot(dense_phi, dense_stress_inv1, 'b-', linewidth=2.5, 
         label=f'Budiansky Form: $\\sigma = 1 / ({poly_inv1[0]:.2f}\\phi + {poly_inv1[1]:.2f})$ ($R^2 = {r2_inv1:.4f}$)')
plt.plot(dense_phi_poly, dense_stress_s3, 'g--', linewidth=1.8, 
         label=f'Direct Cubic Poly ($R^2 = {r2_s3:.4f}$, $\\phi \\leq 10^\\circ$)')
plt.plot(dense_phi_poly, dense_stress_s2, 'm:', linewidth=1.8, 
         label=f'Direct Quadratic Poly ($R^2 = {r2_s2:.4f}$, $\\phi \\leq 10^\\circ$)')

plt.xlabel(r'Initial Misalignment Angle $\phi_0$ (degrees)', fontsize=13, fontweight='bold')
plt.ylabel(r'Lowest Normalized Failure Stress ($-\sigma_{11}^{c,\min} / G_{12}$)', fontsize=13, fontweight='bold')
plt.title(r'Failure Stress Imperfection Sensitivity & Polynomial Fits', fontsize=14, fontweight='bold', pad=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.xlim(0, 16.0)
plt.ylim(0, 0.48)
plt.legend(fontsize=10, loc='upper right')
plt.tight_layout()
plt.savefig('Fig1_Stress_Polynomial_Fit.png', dpi=300)
print("Saved: Fig1_Stress_Polynomial_Fit.png")
plt.close()

# FIGURE 2: Beta Polynomial Fits & Predictions
plt.figure(figsize=(9, 6))
plt.plot(phi_arr, beta_arr, 'ko', markersize=9, zorder=5, label='FE Results (Calculated)')
plt.plot(uncalc_phis, uncalc_b, 'r^', markersize=8, zorder=5, label='Predicted (Uncalculated Models)')

plt.plot(dense_phi, dense_beta_laurent, 'b-', linewidth=2.5, 
         label=f'Laurent Model: $\\beta = \\frac{{{A_l:.2f}}}{{\\phi}} + {B_l:.2f}\\phi {C_l:+.2f}$ ($R^2 = {r2_laurent:.4f}$)')
plt.plot(dense_phi_poly, dense_beta_s3, 'g--', linewidth=1.8, 
         label=f'Direct Cubic Poly ($R^2 = {r2_b3:.4f}$, $\\phi \\leq 10^\\circ$)')
plt.plot(dense_phi_poly, dense_beta_s2, 'm:', linewidth=1.8, 
         label=f'Direct Quadratic Poly ($R^2 = {r2_b2:.4f}$, $\\phi \\leq 10^\\circ$)')

plt.axvline(phi_min_beta, color='gray', linestyle='-.', alpha=0.7, 
            label=f'Reversal Angle: $\\phi^* \\approx {phi_min_beta:.1f}^\\circ$')

plt.xlabel(r'Initial Misalignment Angle $\phi_0$ (degrees)', fontsize=13, fontweight='bold')
plt.ylabel(r'Optimal Kink-Band Angle $\beta^*$ (degrees)', fontsize=13, fontweight='bold')
plt.title(r'Optimal Kink-Band Angle vs. Misalignment & Prediction Curves', fontsize=14, fontweight='bold', pad=12)
plt.grid(True, linestyle='--', alpha=0.6)
plt.xlim(0, 16.0)
plt.legend(fontsize=10, loc='upper center')
plt.tight_layout()
plt.savefig('Fig2_Beta_Polynomial_Fit.png', dpi=300)
print("Saved: Fig2_Beta_Polynomial_Fit.png")
plt.close()

# FIGURE 3: Master 2-Panel Summary Figure — Unnormalized [MPa], 1:1 A4 Print Scale
# Exact de-normalization matching Kink_Band_Angle_Study_rev2 (Vf_true = 0.68):
# SCALE_REV2_MPA = G_comp_post_rev2 * (0.68 / 0.60) = 3453.6943 MPa
E_m_post, nu_m_post = 3000.0, 0.356
E_f_post, nu_f_post = 105000.0, 0.263
G_m_post = E_m_post / (2.0 * (1.0 + nu_m_post))
G_f_post = E_f_post / (2.0 * (1.0 + nu_f_post))
G_comp_post_rev2 = (G_m_post * G_f_post) / (nu_f_post * G_m_post + nu_m_post * G_f_post)
SCALE_REV2_MPA = G_comp_post_rev2 * (0.68 / 0.60)  # 3453.6943 MPa

stress_arr_mpa = stress_arr * SCALE_REV2_MPA
uncalc_s_mpa = uncalc_s * SCALE_REV2_MPA
dense_stress_inv1_mpa = dense_stress_inv1 * SCALE_REV2_MPA
s_15_mpa = s_15 * SCALE_REV2_MPA

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['DejaVu Sans'],
    'mathtext.fontset': 'stixsans',
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.linewidth': 0.8,
})

# Authored at true 1:1 print width for 0.95\textwidth (W_print = 5.957 in)
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(5.96, 6.20), sharex=True)

# --- Panel (a): Critical Compressive Stress [MPa] ---
ax1.plot(phi_arr, stress_arr_mpa, 'ks', markersize=5.2, zorder=5, label='FE data points (calibrated)')
ax1.plot(uncalc_phis, uncalc_s_mpa, 'r^', markersize=4.8, zorder=5, label='Model predictions')
ax1.plot(dense_phi, dense_stress_inv1_mpa, 'b-', linewidth=1.65,
         label=f'Reciprocal fit ($R^2 = {r2_inv1:.4f}$)')
ax1.plot(15.0, s_15_mpa, marker='*', markersize=10.0, color='crimson', markeredgecolor='black',
         markeredgewidth=0.5, zorder=6, label=f'Pred. at $\\phi_0 = 15^\\circ$ ({s_15_mpa:.0f} MPa)')

ax1.set_ylabel(r'Critical compressive stress $-\sigma_{11}^{c}$ [MPa]', fontsize=9.2)
ax1.set_title(r'(a) Compressive Failure Stress Prediction', fontsize=9.8, fontweight='bold', pad=6)
ax1.grid(True, linestyle='--', linewidth=0.5, alpha=0.55)
ax1.set_xlim(0.0, 16.0)
ax1.set_xticks([0, 2, 4, 6, 8, 10, 12, 14, 16])
ax1.set_ylim(0, 1720)
ax1.set_yticks([0, 200, 400, 600, 800, 1000, 1200, 1400, 1600])
ax1.tick_params(axis='both', labelsize=8.2)
ax1.spines['top'].set_visible(False)
ax1.spines['right'].set_visible(False)
ax1.legend(loc='upper right', fontsize=8.0, frameon=True, framealpha=0.95,
           edgecolor='#CCCCCC', borderpad=0.45, labelspacing=0.35, handlelength=1.8)

# Non-overlapping point annotations on Panel (a) (all >= 7.6 pt)
stress_offsets = {
    0.5:  (7,  3, 'left'),
    1.0:  (7,  3, 'left'),
    1.5:  (7,  3, 'left'),
    2.0:  (7,  3, 'left'),
    2.5:  (7,  3, 'left'),
    3.0:  (7,  7, 'left'),
    5.0:  (0,  8, 'center'),
    10.0: (0,  8, 'center'),
}
for p, s_mpa in zip(phi_arr, stress_arr_mpa):
    dx, dy, ha = stress_offsets[p]
    ax1.annotate(f"{s_mpa:.0f}", (p, s_mpa), xytext=(dx, dy), textcoords='offset points',
                 ha=ha, va='bottom', fontsize=7.6, fontweight='bold', color='#111111')

ax1.annotate(f"{s_15_mpa:.0f} MPa\n($15^\\circ$)", (15.0, s_15_mpa), xytext=(0, 10),
             textcoords='offset points', ha='center', va='bottom', fontsize=7.8,
             fontweight='bold', color='crimson')

# --- Panel (b): Natural Kink-Band Angle [deg] ---
ax2.plot(phi_arr, beta_arr, 'ks', markersize=5.2, zorder=5, label='FE data points (calibrated)')
ax2.plot(uncalc_phis, uncalc_b, 'r^', markersize=4.8, zorder=5, label='Model predictions')
ax2.plot(dense_phi, dense_beta_laurent, 'b-', linewidth=1.65,
         label=f'Laurent fit ($R^2 = {r2_laurent:.4f}$)')
ax2.plot(15.0, b_15, marker='*', markersize=10.0, color='crimson', markeredgecolor='black',
         markeredgewidth=0.5, zorder=6, label=f'Pred. at $\\phi_0 = 15^\\circ$ ({b_15:.1f}$^\\circ$)')
ax2.axvline(phi_min_beta, color='#777777', linestyle='-.', linewidth=1.0, alpha=0.85,
            label=f'Reversal $\\phi_0^* \\approx {phi_min_beta:.1f}^\\circ$')

ax2.set_xlabel(r'Initial misalignment angle $\phi_0$ [$^\circ$]', fontsize=9.2)
ax2.set_ylabel(r'Natural kink-band angle $\beta^*$ [$^\circ$]', fontsize=9.2)
ax2.set_title(r'(b) Natural Kink-Band Angle Prediction', fontsize=9.8, fontweight='bold', pad=6)
ax2.grid(True, linestyle='--', linewidth=0.5, alpha=0.55)
ax2.set_xlim(0.0, 16.0)
ax2.set_ylim(4.2, 20.8)
ax2.set_yticks([6, 8, 10, 12, 14, 16, 18, 20])
ax2.tick_params(axis='both', labelsize=8.2)
ax2.spines['top'].set_visible(False)
ax2.spines['right'].set_visible(False)
ax2.legend(loc='upper center', bbox_to_anchor=(0.48, 0.99), fontsize=8.0, frameon=True,
           framealpha=0.95, edgecolor='#CCCCCC', borderpad=0.45, labelspacing=0.35, handlelength=1.8)

# Non-overlapping point annotations on Panel (b) (all >= 7.6 pt)
beta_offsets = {
    0.5:  (7,    0, 'left',   'center'),
    1.0:  (-5, -10, 'right',  'top'),
    1.5:  (5,    5, 'left',   'bottom'),
    2.0:  (-2, -10, 'center', 'top'),
    2.5:  (0,    8, 'center', 'bottom'),
    3.0:  (1,  -10, 'center', 'top'),
    5.0:  (0,    8, 'center', 'bottom'),
    10.0: (0,    8, 'center', 'bottom'),
}
for p, b in zip(phi_arr, beta_arr):
    dx, dy, ha, va = beta_offsets[p]
    kw = {'bbox': dict(boxstyle='round,pad=0.08', fc='white', ec='none', alpha=0.88)} if p == 2.5 else {}
    ax2.annotate(f"{b:.0f}$^\\circ$", (p, b), xytext=(dx, dy), textcoords='offset points',
                 ha=ha, va=va, fontsize=7.6, fontweight='bold', color='#111111', **kw)

ax2.annotate(f"{b_15:.1f}$^\\circ$\n($15^\\circ$)", (15.0, b_15), xytext=(-2, 9),
             textcoords='offset points', ha='center', va='bottom', fontsize=7.8,
             fontweight='bold', color='crimson')

fig.subplots_adjust(left=0.135, right=0.975, bottom=0.080, top=0.955, hspace=0.16)
fig.savefig('Fig3_Master_Fit_Summary.png', dpi=300)
fig.savefig('Fig3_Master_Fit_Summary.pdf')
os.makedirs('Report_figures', exist_ok=True)
fig.savefig(os.path.join('Report_figures', 'Fig3_Master_Fit_Summary.png'), dpi=300)
fig.savefig(os.path.join('Report_figures', 'Fig3_Master_Fit_Summary.pdf'))
print(f"Saved: Fig3_Master_Fit_Summary.png/.pdf (SCALE_REV2_MPA = {SCALE_REV2_MPA:.4f} MPa, s_15 = {s_15_mpa:.1f} MPa)")
plt.close()

# --- 7. CLI Query Mode ---
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Predict Kink-Band failure stress and optimal angle beta.')
    parser.add_argument('--phi', type=float, default=None, help='Input initial fiber misalignment phi_0 in degrees')
    args = parser.parse_args()
    
    if args.phi is not None:
        s_val, b_val = predict(args.phi)
        print("\n==================================================")
        print(f"  PREDICTION QUERY FOR phi_0 = {args.phi:.2f} deg")
        print("==================================================")
        print(f"  Predicted Critical Stress (-sigma_11/G_12) : {s_val:.5f}")
        print(f"  Predicted Natural Kink Band Angle (beta*) : {b_val:.2f} deg")
        print("==================================================")
