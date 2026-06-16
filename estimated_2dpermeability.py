import json
import math
import numpy as np
import pandas as pd
from scipy.optimize import fsolve
import warnings

warnings.filterwarnings('ignore', 'The iteration is not making good progress')


def format_name(lam_number):
    lam_number = lam_number if len(lam_number) == 3 else format_name('0' + lam_number)
    return lam_number


n_lam = 100

ml_targets = []

print(f"--- Extracting 3D Property Estimates for ML Targets ---")

for i in range(0, n_lam):
    lam_number = "Lam_" + format_name(str(i))

    database  = f"/data_per_lamina/{lam_number}"
    file_name = f"/analysis/{lam_number}_pore_analysis.json"
    file_path = database + file_name

    # Step 0: Data loading and preparation
    try:
        with open(file_path, 'r') as f:
            data = json.load(f)
    except FileNotFoundError:
        continue

    phi_2d = data['global']['porosity_percent'] / 100.0

    diameters_um = [pore['equivalent_diameter_um'] for pore in data['pores']]
    r_max = max(diameters_um) / 2.0
    r_min = min(diameters_um) / 2.0

    d_e = 2.0
    d_f = d_e - (math.log(phi_2d) / math.log(r_min / r_max))

    # Sanity check: d_f must lie within physical geometric bounds [1.0, 2.0].
    # Samples outside this range are flagged as invalid and excluded from the ML dataset.
    if not (1.0 <= d_f <= 2.0):
        print(f"[{lam_number}] INVALID d_f ({d_f:.4f}). Flagging as NaN.")
        ml_targets.append({
            'lamina_id':  lam_number,
            'd_f_2d':     d_f,
            'K_3D_um2':   np.nan,
            'log10_K_3D': np.nan,
            'rock_class': 'Invalid'
        })
        continue

    print(f"[{lam_number}] Processing -> Phi_2D: {phi_2d:.4f}, d_f: {d_f:.4f}")

    # Step 1: 3D porosity assumption (Equation 6)
    phi_3d = phi_2d

    # Step 2: Tortuosity fractal dimension D_T (Equation 14)
    def eq14_residual(D_T):
        # D_T must be strictly within (1.0, 1.25) per physical constraints
        if D_T <= 1.0 or D_T >= 1.25:
            return 1e6

        term1    = (5 - 4 * D_T) * np.log(phi_3d) / np.log(r_min / r_max)
        D_f_temp = 3 - term1

        # D_f in 3D must lie within (2.0, 3.0)
        if D_f_temp <= 2.0 or D_f_temp >= 3.0:
            return 1e6

        term2 = term1 + 1
        term3 = (np.log(3 - term1) - np.log(2 - term1)) / np.log(phi_3d)

        RHS = term2 + term1 * term3
        return RHS - D_T

    D_T_solution = fsolve(eq14_residual, 1.1)[0]

    # Step 3: 3D pore fractal dimension D_f (Equation 13)
    term1_final = (5 - 4 * D_T_solution) * np.log(phi_3d) / np.log(r_min / r_max)
    D_f_3D      = 3 - term1_final

    # Step 4: Representative volume and 3D pore radii (Equations 9 and 10)
    def eq9_10_residual(V):
        if V <= 0:
            return 1e6

        exp_r    = (4 * D_T_solution - 4) / (5 - 4 * D_T_solution)
        r_3D_max = r_max * ((2 * r_max) / (V**(1/3)))**exp_r
        r_3D_min = r_min * ((2 * r_min) / (V**(1/3)))**exp_r

        term_a_num = np.pi * D_f_3D * (r_3D_max**(3 - D_T_solution))
        term_a_den = 4 * phi_3d * (3 - D_T_solution - D_f_3D)
        term_b     = 1 - (r_3D_min / r_3D_max)**(3 - D_T_solution - D_f_3D)

        base = (term_a_num / term_a_den) * term_b
        if base <= 0:
            return 1e6

        V_calc = base**(3 / (3 - D_T_solution))
        return V_calc - V

    V_initial_guess = (4/3) * np.pi * (r_max**3) / phi_3d
    V_solution      = fsolve(eq9_10_residual, V_initial_guess)[0]

    exp_r_final = (4 * D_T_solution - 4) / (5 - 4 * D_T_solution)
    r_3D_max    = r_max * ((2 * r_max) / (V_solution**(1/3)))**exp_r_final
    r_3D_min    = r_min * ((2 * r_min) / (V_solution**(1/3)))**exp_r_final

    # Step 5: 3D permeability K_3D (Equation 16)
    num_k = np.pi * D_f_3D * (2**D_T_solution) * (r_3D_max**D_f_3D) * \
            (r_3D_max**(3 - D_f_3D + D_T_solution) - r_3D_min**(3 - D_f_3D + D_T_solution))

    den_k = 16 * (V_solution**((1 + D_T_solution)/3)) * (3 - D_f_3D + D_T_solution)

    K_3D = num_k / den_k

    # log10 transform for numerically stable regression; small offset prevents log(0)
    log10_K_3D = np.log10(K_3D + 1e-30)

    # Rock classification based on permeability cutoff
    CUTOFF_LIMIT = 1e-6
    if K_3D < CUTOFF_LIMIT:
        rock_class = "Impermeável"
    else:
        rock_class = "Permeável"

    ml_targets.append({
        'lamina_id':  lam_number,
        'd_f_2d':     round(d_f, 4),
        'K_3D_um2':   K_3D,
        'log10_K_3D': round(log10_K_3D, 4),
        'rock_class': rock_class
    })

# Export ML target dataset
df_targets = pd.DataFrame(ml_targets)

output_csv = "permeability_targets.csv"
df_targets.to_csv(output_csv, index=False)

print(f"\nFinished. ML targets saved to '{output_csv}'.")
print(df_targets['rock_class'].value_counts())
