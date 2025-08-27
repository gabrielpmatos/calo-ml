import h5py
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit
# Configuration
filename = '/nevis/katya01/data/users/mbressan/calo-ml/samples/hdf5/calo_ml_LATEST_TEST.h5'
PLOT_DIR = 'plots'
show_plots = False

# Conversion factors for x->eta, y->phi
X_TO_ETA = 0.025 / 36
Y_TO_PHI = 0.025 / 36

def gaussian(x, amp, mu, sigma):
    return amp * np.exp(-(x - mu)**2 / (2 * sigma**2))

def opening_angle_from_p(px1, py1, pz1, px2, py2, pz2):
    p1 = np.stack([px1, py1, pz1], axis=-1)
    p2 = np.stack([px2, py2, pz2], axis=-1)
    n1 = np.linalg.norm(p1, axis=-1)
    n2 = np.linalg.norm(p2, axis=-1)
    # avoid division by zero
    valid = (n1 > 0) & (n2 > 0)
    cospsi = np.empty_like(n1, dtype=float)
    cospsi.fill(np.nan)
    cospsi[valid] = (np.sum(p1[valid]*p2[valid], axis=-1) / (n1[valid]*n2[valid]))
    cospsi = np.clip(cospsi, -1.0, 1.0)
    psi = np.arccos(cospsi)  # radians
    return psi  # stable even when pT ~ 0

# Load the HDF5 file
with h5py.File(filename, 'r') as f:
    # Load ALP data
    event_numbers = f['jets']['event_number'][:]
    particle_e = f['jets']['particle_e'][:]  # ALP energy
    particle_m = f['jets']['particle_m'][:]  # ALP truth mass
    particle_pz = f['jets']['particle_pz'][:]  # ALP longitudinal momentum
    m_reco = f['jets']['photon_jets_gnn_optuna_s3_t13_particle_m'][:]  # Reco mass
    truth_label = f['jets']['truth_label'][:]  # Truth label
    
    # Load transformer score
    transformer_score = f['jets']['photon_jets_gnn_optuna_s3_t13_palp'][:]  # Transformer score
    
    # Load daughter particle momenta
    daughter_1_px = f['jets']['daughter_1_px'][:]
    daughter_1_py = f['jets']['daughter_1_py'][:]
    daughter_1_pz = f['jets']['daughter_1_pz'][:]
    daughter_2_px = f['jets']['daughter_2_px'][:]
    daughter_2_py = f['jets']['daughter_2_py'][:]
    daughter_2_pz = f['jets']['daughter_2_pz'][:]
    daughter_1_e = f['jets']['daughter_1_e'][:]
    daughter_2_e = f['jets']['daughter_2_e'][:]

    # Load SSVs
    R_had1 = f['jets']['R_had1'][:]
    R_had = f['jets']['R_had'][:]
    f3 = f['jets']['f3'][:]
    R_eta = f['jets']['R_eta'][:]
    w_eta2 = f['jets']['w_eta2'][:]
    R_phi = f['jets']['R_phi'][:]
    w_stot = f['jets']['w_stot'][:]
    w_s3 = f['jets']['w_s3'][:]
    f_side = f['jets']['f_side'][:]
    dE_s = f['jets']['dE_s'][:]
    E_ratio = f['jets']['E_ratio'][:]
    f1 = f['jets']['f1'][:]

print('Loaded all features')

# Select ALP events
mask = (particle_e > 0) & (particle_m > 0) & (particle_m < 2 * particle_e) & (m_reco > 0)
filtered_events = event_numbers[mask]
filtered_energy = particle_e[mask]
filtered_mass = particle_m[mask]
filtered_m_reco = m_reco[mask]
filtered_transformer_score = transformer_score[mask]

filtered_daughter_1_px = daughter_1_px[mask]
filtered_daughter_1_py = daughter_1_py[mask]
filtered_daughter_1_pz = daughter_1_pz[mask]
filtered_daughter_2_px = daughter_2_px[mask]
filtered_daughter_2_py = daughter_2_py[mask]
filtered_daughter_2_pz = daughter_2_pz[mask]
filtered_daughter_1_e = daughter_1_e[mask]
filtered_daughter_2_e = daughter_2_e[mask]

# Filter SSVs
filtered_R_had1 = R_had1[mask]
filtered_R_had = R_had[mask]
filtered_f3 = f3[mask]
filtered_R_eta = R_eta[mask]
filtered_w_eta2 = w_eta2[mask]
filtered_R_phi = R_phi[mask]
filtered_w_stot = w_stot[mask]
filtered_w_s3 = w_s3[mask]
filtered_f_side = f_side[mask]
filtered_dE_s = dE_s[mask]
filtered_E_ratio = E_ratio[mask]
filtered_f1 = f1[mask]

# Distance from particle gun to front of calorimeter (cm)
L = 1500 # mm

# Calculate daughter particle eta and phi using corrected geometry formula
# Δx = 2L sin(arctan(px/pz)) and similarly for Δy
daughter_1_delta_x = 2 * L * np.sin(np.arctan(filtered_daughter_1_px/filtered_daughter_1_pz))
daughter_1_delta_y = 2 * L * np.sin(np.arctan(filtered_daughter_1_py/filtered_daughter_1_pz))
daughter_2_delta_x = 2 * L * np.sin(np.arctan(filtered_daughter_2_px/filtered_daughter_2_pz))
daughter_2_delta_y = 2 * L * np.sin(np.arctan(filtered_daughter_2_py/filtered_daughter_2_pz))

# Convert to eta and phi coordinates
daughter_1_eta = daughter_1_delta_x * X_TO_ETA
daughter_1_phi = daughter_1_delta_y * Y_TO_PHI
daughter_2_eta = daughter_2_delta_x * X_TO_ETA
daughter_2_phi = daughter_2_delta_y * Y_TO_PHI

# Calculate delta eta and delta phi between daughters
filtered_delta_eta_daughters = np.abs(daughter_1_eta - daughter_2_eta)
filtered_delta_phi_daughters = np.abs(daughter_1_phi - daughter_2_phi)

# Calculate delta x and delta y between daughters (in mm)
filtered_delta_x_daughters = np.abs(daughter_1_delta_x - daughter_2_delta_x)
filtered_delta_y_daughters = np.abs(daughter_1_delta_y - daughter_2_delta_y)

# Handle phi wraparound (ensure delta_phi is between 0 and pi)
filtered_delta_phi_daughters = np.minimum(filtered_delta_phi_daughters, 2*np.pi - filtered_delta_phi_daughters)

print('Calculating ΔR_γγ using three methods')

# Method 1: Calculate ΔR_γγ using eta and phi coordinates
delta_r_gammagamma = np.sqrt(filtered_delta_eta_daughters**2 + filtered_delta_phi_daughters**2)

# Method 2: Calculate ΔR_γγ using opening angle from mass and energy
delta_r_opening_angle = 2 * np.arcsin(filtered_mass / (filtered_energy))

# Method 3: Calculate ΔR_γγ directly from truth momentum vectors
delta_r_truth_vectors = opening_angle_from_p(
    filtered_daughter_1_px, filtered_daughter_1_py, filtered_daughter_1_pz,
    filtered_daughter_2_px, filtered_daughter_2_py, filtered_daughter_2_pz
)

for logy in [True, False]:
    # Plot hists of ΔR, Δx, Δy, etc
    plt.figure(figsize=(20, 12))
    bins=np.linspace(0, 0.06, 51)

    plt.subplot(2, 4, 1)
    if logy: plt.yscale('log')
    plt.hist(delta_r_gammagamma, bins=bins, alpha=0.7, color='blue', edgecolor='black', density=True)
    plt.xlabel(r'$\Delta R_{\gamma\gamma}$ (from $\eta$, $\phi$)')
    plt.ylabel('Density')
    plt.title(r'$\Delta R_{\gamma\gamma}$ (from $\eta$, $\phi$)')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 4, 2)
    if logy: plt.yscale('log')
    plt.hist(delta_r_opening_angle, bins=bins, alpha=0.7, color='green', edgecolor='black', density=True)
    plt.xlabel(r'Opening Angle (from M, E)')
    plt.ylabel('Density')
    plt.title(r'Opening Angle (from M, E)')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 4, 3)
    if logy: plt.yscale('log')
    plt.hist(delta_r_truth_vectors, bins=bins, alpha=0.7, color='cyan', edgecolor='black', density=True)
    plt.xlabel(r'Opening Angle (truth vectors)')
    plt.ylabel('Density')
    plt.title(r'Opening Angle (truth vectors)')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 4, 4)
    if logy: plt.yscale('log')
    plt.hist(filtered_energy, bins=50, alpha=0.7, color='magenta', edgecolor='black', density=True)
    plt.xlabel(r'ALP Energy (GeV)')
    plt.ylabel('Density')
    plt.title(r'ALP Energy Distribution')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 4, 5)
    if logy: plt.yscale('log')
    plt.hist(filtered_delta_eta_daughters, bins=bins/2, alpha=0.7, color='orange', edgecolor='black', density=True)
    plt.xlabel(r'$\Delta\eta_{\gamma\gamma}$')
    plt.ylabel('Density')
    plt.title(r'$\Delta\eta_{\gamma\gamma}$')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 4, 6)
    if logy: plt.yscale('log')
    plt.hist(filtered_delta_phi_daughters, bins=bins/2, alpha=0.7, color='purple', edgecolor='black', density=True)
    plt.xlabel(r'$\Delta\phi_{\gamma\gamma}$')
    plt.ylabel('Density')
    plt.title(r'$\Delta\phi_{\gamma\gamma}$')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 4, 7)
    if logy: plt.yscale('log')
    plt.hist(filtered_delta_x_daughters, bins=bins*500, alpha=0.7, color='red', edgecolor='black', density=True)
    plt.xlabel(r'$\Delta x_{\gamma\gamma}$ (mm)')
    plt.ylabel('Density')
    plt.title(r'$\Delta x_{\gamma\gamma}$')
    plt.grid(True, alpha=0.3)

    plt.subplot(2, 4, 8)
    if logy: plt.yscale('log')
    plt.hist(filtered_delta_y_daughters, bins=bins*500, alpha=0.7, color='brown', edgecolor='black', density=True)
    plt.xlabel(r'$\Delta y_{\gamma\gamma}$ (mm)')
    plt.ylabel('Density')
    plt.title(r'$\Delta y_{\gamma\gamma}$')
    plt.grid(True, alpha=0.3)

    plt.tight_layout()
    if logy:
        plt.savefig(f'{PLOT_DIR}/dr_hists_log.png')
    else:
        plt.savefig(f'{PLOT_DIR}/dr_hists.png')
    if show_plots: plt.show()
    plt.close()
# Calculate mass bias quantities for all events
delta_m_abs = filtered_m_reco - filtered_mass  # Δ(m_reco, m_truth)
delta_m_rel = (filtered_m_reco - filtered_mass) / filtered_mass

# Create binned analysis for ΔR vs mass bias (for all events)
n_bins = 15
bins_mass_bias = np.linspace(0, 0.06, n_bins+1)

# Binning for eta-phi based ΔR
delta_r_bins = bins_mass_bias
delta_r_centers = (delta_r_bins[:-1] + delta_r_bins[1:]) / 2

mean_delta_m_abs = []
mean_delta_m_rel = []
std_delta_m_abs = []
std_delta_m_rel = []
delta_r_bin_centers = []
delta_r_counts = []

for i in range(n_bins):
    mask_bin = (delta_r_gammagamma >= delta_r_bins[i]) & (delta_r_gammagamma < delta_r_bins[i+1])
    if np.sum(mask_bin) > 0:  # Only include bins with data
        mean_delta_m_abs.append(np.mean(delta_m_abs[mask_bin]))
        mean_delta_m_rel.append(np.mean(delta_m_rel[mask_bin]))
        std_delta_m_abs.append(np.std(delta_m_abs[mask_bin]))
        std_delta_m_rel.append(np.std(delta_m_rel[mask_bin]))
        delta_r_bin_centers.append(delta_r_centers[i])
        delta_r_counts.append(np.sum(mask_bin))

# Binning for opening angle based ΔR
delta_r_opening_bins = bins_mass_bias
delta_r_opening_centers = (delta_r_opening_bins[:-1] + delta_r_opening_bins[1:]) / 2

mean_delta_m_abs_opening = []
mean_delta_m_rel_opening = []
std_delta_m_abs_opening = []
std_delta_m_rel_opening = []
delta_r_opening_bin_centers = []
delta_r_opening_counts = []

for i in range(n_bins):
    mask_bin = (delta_r_opening_angle >= delta_r_opening_bins[i]) & (delta_r_opening_angle < delta_r_opening_bins[i+1])
    if np.sum(mask_bin) > 0:  # Only include bins with data
        mean_delta_m_abs_opening.append(np.mean(delta_m_abs[mask_bin]))
        mean_delta_m_rel_opening.append(np.mean(delta_m_rel[mask_bin]))
        std_delta_m_abs_opening.append(np.std(delta_m_abs[mask_bin]))
        std_delta_m_rel_opening.append(np.std(delta_m_rel[mask_bin]))
        delta_r_opening_bin_centers.append(delta_r_opening_centers[i])
        delta_r_opening_counts.append(np.sum(mask_bin))

print('Creating binned analysis for truth mass vs mass bias')
mass_bins = np.linspace(0, np.max(filtered_mass), n_bins+1)
mass_centers = (mass_bins[:-1] + mass_bins[1:]) / 2

mean_delta_m_abs_vs_mass = []
mean_delta_m_rel_vs_mass = []
std_delta_m_abs_vs_mass = []
std_delta_m_rel_vs_mass = []
mass_bin_centers = []
mass_counts = []

for i in range(n_bins):
    mask_bin = (filtered_mass >= mass_bins[i]) & (filtered_mass < mass_bins[i+1])
    if np.sum(mask_bin) > 0:  # Only include bins with data
        mean_delta_m_abs_vs_mass.append(np.mean(delta_m_abs[mask_bin]))
        mean_delta_m_rel_vs_mass.append(np.mean(delta_m_rel[mask_bin]))
        std_delta_m_abs_vs_mass.append(np.std(delta_m_abs[mask_bin]))
        std_delta_m_rel_vs_mass.append(np.std(delta_m_rel[mask_bin]))
        mass_bin_centers.append(mass_centers[i])
        mass_counts.append(np.sum(mask_bin))

print('Creating binned analysis for delta eta vs mass bias')
delta_eta_bins = bins_mass_bias/2
delta_eta_centers = (delta_eta_bins[:-1] + delta_eta_bins[1:]) / 2

mean_delta_m_abs_vs_deta = []
mean_delta_m_rel_vs_deta = []
std_delta_m_abs_vs_deta = []
std_delta_m_rel_vs_deta = []
delta_eta_bin_centers = []
delta_eta_counts = []

for i in range(n_bins):
    mask_bin = (filtered_delta_eta_daughters >= delta_eta_bins[i]) & (filtered_delta_eta_daughters < delta_eta_bins[i+1])
    if np.sum(mask_bin) > 0:  # Only include bins with data
        mean_delta_m_abs_vs_deta.append(np.mean(delta_m_abs[mask_bin]))
        mean_delta_m_rel_vs_deta.append(np.mean(delta_m_rel[mask_bin]))
        std_delta_m_abs_vs_deta.append(np.std(delta_m_abs[mask_bin]))
        std_delta_m_rel_vs_deta.append(np.std(delta_m_rel[mask_bin]))
        delta_eta_bin_centers.append(delta_eta_centers[i])
        delta_eta_counts.append(np.sum(mask_bin))

print('Creating binned analysis for delta phi vs mass bias')
delta_phi_bins = bins_mass_bias/2
delta_phi_centers = (delta_phi_bins[:-1] + delta_phi_bins[1:]) / 2

mean_delta_m_abs_vs_dphi = []
mean_delta_m_rel_vs_dphi = []
std_delta_m_abs_vs_dphi = []
std_delta_m_rel_vs_dphi = []
delta_phi_bin_centers = []
delta_phi_counts = []

for i in range(n_bins):
    mask_bin = (filtered_delta_phi_daughters >= delta_phi_bins[i]) & (filtered_delta_phi_daughters < delta_phi_bins[i+1])
    if np.sum(mask_bin) > 0:  # Only include bins with data
        mean_delta_m_abs_vs_dphi.append(np.mean(delta_m_abs[mask_bin]))
        mean_delta_m_rel_vs_dphi.append(np.mean(delta_m_rel[mask_bin]))
        std_delta_m_abs_vs_dphi.append(np.std(delta_m_abs[mask_bin]))
        std_delta_m_rel_vs_dphi.append(np.std(delta_m_rel[mask_bin]))
        delta_phi_bin_centers.append(delta_phi_centers[i])
        delta_phi_counts.append(np.sum(mask_bin))

print('Creating mass bias plots (3 rows, 5 columns)')
fig, axes = plt.subplots(3, 5, figsize=(25, 15))
fig.suptitle('Mass Bias Analysis with Event Count Distributions', fontsize=16, y=0.98)

# Top row: Relative mass bias with error bars
# Column 1: Mean relative mass bias vs Truth Mass
axes[0,0].errorbar(mass_bin_centers, mean_delta_m_rel_vs_mass, yerr=std_delta_m_rel_vs_mass,
                   fmt='ro-', markersize=4, capsize=3, capthick=1)
axes[0,0].set_xlabel('Truth Mass [GeV]')
axes[0,0].set_ylabel('Mean Relative Mass Bias')
axes[0,0].grid(True, alpha=0.3)
axes[0,0].set_title('Relative Mass Bias vs Truth Mass')
mult = [i*j for i, j in zip(mean_delta_m_rel_vs_mass, mass_counts)]
print(np.sum(mult))
print(mult)

# Column 2: Mean relative mass bias vs ΔR (opening angle)
axes[0,1].errorbar(delta_r_opening_bin_centers, mean_delta_m_rel_opening, yerr=std_delta_m_rel_opening, 
                   fmt='co-', markersize=4, capsize=3, capthick=1)
axes[0,1].set_xlabel(r'$\Delta R_{\gamma\gamma}$ (from M, E)')
axes[0,1].set_ylabel('Mean Relative Mass Bias')
axes[0,1].grid(True, alpha=0.3)
axes[0,1].set_title('Relative Mass Bias vs Opening Angle (from M, E)')
print("Delta R:")
mult = [i*j for i, j in zip(mean_delta_m_rel_opening, delta_r_opening_counts)]
print(np.sum(mult))
print(mult)

# Column 3: Mean relative mass bias vs ΔR (eta-phi)
axes[0,2].errorbar(delta_r_bin_centers, mean_delta_m_rel, yerr=std_delta_m_rel, 
                   fmt='bo-', markersize=4, capsize=3, capthick=1)
axes[0,2].set_xlabel(r'$\Delta R_{\gamma\gamma}$ (from $\eta$, $\phi$)')
axes[0,2].set_ylabel('Mean Relative Mass Bias')
axes[0,2].grid(True, alpha=0.3)
axes[0,2].set_title('Relative Mass Bias vs ΔR (Eta-Phi)')
print("Delta R (eta-phi):")
mult = [i*j for i, j in zip(mean_delta_m_rel, delta_r_counts)]
print(np.sum(mult))
print(mult)

exit()
# Column 4: Mean relative mass bias vs Delta Eta
axes[0,3].errorbar(delta_eta_bin_centers, mean_delta_m_rel_vs_deta, yerr=std_delta_m_rel_vs_deta,
                   fmt='go-', markersize=4, capsize=3, capthick=1)
axes[0,3].set_xlabel(r'$\Delta\eta_{\gamma\gamma}$')
axes[0,3].set_ylabel('Mean Relative Mass Bias')
axes[0,3].grid(True, alpha=0.3)
axes[0,3].set_title('Relative Mass Bias vs Δη')

# Column 5: Mean relative mass bias vs Delta Phi
axes[0,4].errorbar(delta_phi_bin_centers, mean_delta_m_rel_vs_dphi, yerr=std_delta_m_rel_vs_dphi,
                   fmt='mo-', markersize=4, capsize=3, capthick=1)
axes[0,4].set_xlabel(r'$\Delta\phi_{\gamma\gamma}$')
axes[0,4].set_ylabel('Mean Relative Mass Bias')
axes[0,4].grid(True, alpha=0.3)
axes[0,4].set_title('Relative Mass Bias vs Δφ')

# Middle row: Absolute mass bias with error bars
# Column 1: Mean absolute mass bias vs Truth Mass
axes[1,0].errorbar(mass_bin_centers, mean_delta_m_abs_vs_mass, yerr=std_delta_m_abs_vs_mass,
                   fmt='ro-', markersize=4, capsize=3, capthick=1)
axes[1,0].set_xlabel('Truth Mass [GeV]')
axes[1,0].set_ylabel('Mean Absolute Mass Bias [GeV]')
axes[1,0].grid(True, alpha=0.3)
axes[1,0].set_title('Absolute Mass Bias vs Truth Mass')
print(f'mass_bins: {mass_bins}, mean: {mean_delta_m_abs_vs_mass}, yerr: {std_delta_m_abs_vs_mass}')


# Column 2: Mean absolute mass bias vs ΔR (opening angle)
axes[1,1].errorbar(delta_r_opening_bin_centers, mean_delta_m_abs_opening, yerr=std_delta_m_abs_opening,
                   fmt='co-', markersize=4, capsize=3, capthick=1)
axes[1,1].set_xlabel(r'$\Delta R_{\gamma\gamma}$ (from M, E)')
axes[1,1].set_ylabel('Mean Absolute Mass Bias [GeV]')
axes[1,1].grid(True, alpha=0.3)
axes[1,1].set_title('Absolute Mass Bias vs ΔR (Opening Angle)')

# Column 3: Mean absolute mass bias vs ΔR (eta-phi)
axes[1,2].errorbar(delta_r_bin_centers, mean_delta_m_abs, yerr=std_delta_m_abs,
                   fmt='bo-', markersize=4, capsize=3, capthick=1)
axes[1,2].set_xlabel(r'$\Delta R_{\gamma\gamma}$ (from $\eta$, $\phi$)')
axes[1,2].set_ylabel('Mean Absolute Mass Bias [GeV]')
axes[1,2].grid(True, alpha=0.3)
axes[1,2].set_title('Absolute Mass Bias vs ΔR (Eta-Phi)')

# Column 4: Mean absolute mass bias vs Delta Eta
axes[1,3].errorbar(delta_eta_bin_centers, mean_delta_m_abs_vs_deta, yerr=std_delta_m_abs_vs_deta,
                   fmt='go-', markersize=4, capsize=3, capthick=1)
axes[1,3].set_xlabel(r'$\Delta\eta_{\gamma\gamma}$')
axes[1,3].set_ylabel('Mean Absolute Mass Bias [GeV]')
axes[1,3].grid(True, alpha=0.3)
axes[1,3].set_title('Absolute Mass Bias vs Δη')

# Column 5: Mean absolute mass bias vs Delta Phi
axes[1,4].errorbar(delta_phi_bin_centers, mean_delta_m_abs_vs_dphi, yerr=std_delta_m_abs_vs_dphi,
                   fmt='mo-', markersize=4, capsize=3, capthick=1)
axes[1,4].set_xlabel(r'$\Delta\phi_{\gamma\gamma}$')
axes[1,4].set_ylabel('Mean Absolute Mass Bias [GeV]')
axes[1,4].grid(True, alpha=0.3)
axes[1,4].set_title('Absolute Mass Bias vs Δφ')

# Bottom row: Event count histograms
# Column 1: Truth Mass distribution
axes[2,0].bar(mass_bin_centers, mass_counts, width=np.diff(mass_bins)[0]*0.8, 
              color='red', alpha=0.6, edgecolor='darkred')
axes[2,0].set_xlabel('Truth Mass [GeV]')
axes[2,0].set_ylabel('Event Count')
axes[2,0].grid(True, alpha=0.3)
axes[2,0].set_title('Event Distribution: Truth Mass')

# Column 2: ΔR (opening angle) distribution
axes[2,1].bar(delta_r_opening_bin_centers, delta_r_opening_counts, 
              width=np.diff(delta_r_opening_bins)[0]*0.8, 
              color='cyan', alpha=0.6, edgecolor='darkcyan')
axes[2,1].set_xlabel(r'$\Delta R_{\gamma\gamma}$ (from M, E)')
axes[2,1].set_ylabel('Event Count')
axes[2,1].grid(True, alpha=0.3)
axes[2,1].set_title('Event Distribution: ΔR (Opening Angle)')

# Column 3: ΔR (eta-phi) distribution
axes[2,2].bar(delta_r_bin_centers, delta_r_counts, width=np.diff(delta_r_bins)[0]*0.8,
              color='blue', alpha=0.6, edgecolor='darkblue')
axes[2,2].set_xlabel(r'$\Delta R_{\gamma\gamma}$ (from $\eta$, $\phi$)')
axes[2,2].set_ylabel('Event Count')
axes[2,2].grid(True, alpha=0.3)
axes[2,2].set_title('Event Distribution: ΔR (Eta-Phi)')

# Column 4: Delta Eta distribution
axes[2,3].bar(delta_eta_bin_centers, delta_eta_counts, width=np.diff(delta_eta_bins)[0]*0.8,
              color='green', alpha=0.6, edgecolor='darkgreen')
axes[2,3].set_xlabel(r'$\Delta\eta_{\gamma\gamma}$')
axes[2,3].set_ylabel('Event Count')
axes[2,3].grid(True, alpha=0.3)
axes[2,3].set_title('Event Distribution: Δη')

# Column 5: Delta Phi distribution
axes[2,4].bar(delta_phi_bin_centers, delta_phi_counts, width=np.diff(delta_phi_bins)[0]*0.8,
              color='magenta', alpha=0.6, edgecolor='darkmagenta')
axes[2,4].set_xlabel(r'$\Delta\phi_{\gamma\gamma}$')
axes[2,4].set_ylabel('Event Count')
axes[2,4].grid(True, alpha=0.3)
axes[2,4].set_title('Event Distribution: Δφ')

plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/mass_bias_analysis.png', dpi=150, bbox_inches='tight')
if show_plots: plt.show()
plt.close()

# Add histogram analysis using existing binning structure
print('Creating histogram analysis plots using existing binning')

def create_histogram_subplot(var_title, var_data, var_bins, filename):
    """Create 4x5 histogram plot using existing binning structure"""
    fig, axes = plt.subplots(int(np.ceil(n_bins/5)), 5, figsize=(20, 16))
    fig.suptitle(f'Mass Bias Distributions vs {var_title}', fontsize=16, y=0.98)
    
    for i in range(n_bins):
        row = i // 5
        col = i % 5
        
        # Use same binning logic as existing code
        mask_bin = (var_data >= var_bins[i]) & (var_data < var_bins[i+1])
        
        if np.sum(mask_bin) > 50:  # Only plot if sufficient statistics
            delta_m_bin = delta_m_abs[mask_bin]
            
            # Create histogram
            counts, bin_edges = np.histogram(delta_m_bin, bins=50, density=True)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            
            # Plot histogram
            axes[row, col].hist(delta_m_bin, bins=50, density=True, 
                               alpha=0.7, color='lightblue', edgecolor='black')
            
            # Fit Gaussian
            try:
                amp_guess = np.max(counts)
                mu_guess = np.mean(delta_m_bin)
                sigma_guess = np.std(delta_m_bin)
                
                popt, pcov = curve_fit(gaussian, bin_centers, counts, 
                                     p0=[amp_guess, mu_guess, sigma_guess], maxfev=2000)
                
                amp_fit, mu_fit, sigma_fit = popt
                
                # Plot fitted Gaussian
                x_fit = np.linspace(np.min(delta_m_bin), np.max(delta_m_bin), 100)
                y_fit = gaussian(x_fit, amp_fit, mu_fit, sigma_fit)
                axes[row, col].plot(x_fit, y_fit, 'r-', linewidth=2)
                
                # Add legend
                legend_text = f'μ = {mu_fit:.3f}\nσ = {abs(sigma_fit):.3f}\nN = {np.sum(mask_bin)}\nmean={np.mean(delta_m_bin):.3f}\nstddev={np.std(delta_m_bin):.3f}'
                axes[row, col].text(0.05, 0.95, legend_text, transform=axes[row, col].transAxes,
                                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='white', alpha=0.8),
                                   fontsize=8)
                
            except (RuntimeError, ValueError):
                # If fitting fails
                mean_val = np.mean(delta_m_bin)
                std_val = np.std(delta_m_bin)
                legend_text = f'μ = {mean_val:.3f}\nσ = {std_val:.3f}\nN = {np.sum(mask_bin)}'
                axes[row, col].text(0.05, 0.95, legend_text, transform=axes[row, col].transAxes,
                                   verticalalignment='top', bbox=dict(boxstyle='round', facecolor='yellow', alpha=0.8),
                                   fontsize=8)
            
            # Set title with bin range
            bin_range_text = f'{var_bins[i]:.4f} - {var_bins[i+1]:.4f}'
            axes[row, col].set_title(f'Bin {i+1}: {bin_range_text}', fontsize=9)
            
        else:
            # Not enough statistics
            axes[row, col].text(0.5, 0.5, f'Bin {i+1}\nN = {np.sum(mask_bin)}\n(insufficient data)', 
                               transform=axes[row, col].transAxes, ha='center', va='center')
            bin_range_text = f'{var_bins[i]:.4f} - {var_bins[i+1]:.4f}'
            axes[row, col].set_title(f'Bin {i+1}: {bin_range_text}', fontsize=9)
        
        # Set labels
        axes[row, col].set_xlabel('m_reco - m_truth [GeV]', fontsize=8)
        axes[row, col].set_ylabel('Density', fontsize=8)
        axes[row, col].grid(True, alpha=0.3)
        axes[row, col].tick_params(labelsize=7)
    
    plt.tight_layout()
    plt.savefig(f'{PLOT_DIR}/mass_bias_dists_{filename}.png', dpi=150, bbox_inches='tight')
    if show_plots: plt.show()
    plt.close()
    print(f'Completed {var_title} histogram plot')

# Create histogram plots using existing binning
create_histogram_subplot('Mass [GeV]', filtered_mass, mass_bins, 'mass')
create_histogram_subplot(r'$\Delta R_{\gamma\gamma}$ (from $\eta$, $\phi$)', delta_r_gammagamma, delta_r_bins, 'delta_R_etaphi')
create_histogram_subplot(r'$\Delta R_{\gamma\gamma}$ (from M, E)', delta_r_opening_angle, delta_r_opening_bins, 'delta_R_opening')
create_histogram_subplot(r'$\Delta\eta_{\gamma\gamma}$', filtered_delta_eta_daughters, delta_eta_bins, 'delta_eta')
create_histogram_subplot(r'$\Delta\phi_{\gamma\gamma}$', filtered_delta_phi_daughters, delta_phi_bins, 'delta_phi')

for mass_range in ['< 2', '> 2']:
    print(f"\nAnalyzing mass range: {mass_range} GeV")
    
    # Apply mass range filtering
    if mass_range == '< 2':
        # Focus on ALPs with truth mass less than 2 GeV
        mass_mask = filtered_mass < 2.0
        title_suffix = "(<2 GeV)"
    else:  # mass_range == '> 2'
        # Focus on ALPs with truth mass greater than 2 GeV for outlier analysis
        mass_mask = filtered_mass > 2.0
        title_suffix = "(>2 GeV)"
    
    mass_range_delta_r = delta_r_gammagamma[mass_mask]
    mass_range_delta_m_rel = delta_m_rel[mass_mask]
    mass_range_events = filtered_events[mass_mask]

    print(f"Number of events in {mass_range} GeV range: {np.sum(mass_mask)}")
    
    if np.sum(mass_mask) < 10:  # Skip if too few events
        print(f"Too few events in {mass_range} GeV range, skipping...")
        continue

    # Calculate mean and std of relative error in this mass range
    mean_rel_error = np.mean(mass_range_delta_m_rel)
    std_rel_error = np.std(mass_range_delta_m_rel)
    
    print(f"Mean relative error: {mean_rel_error:.4f}")
    print(f"Std relative error: {std_rel_error:.4f}")

    # Find outlier events (3σ away from mean)
    outlier_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) > 3 * std_rel_error
    outlier_delta_r = mass_range_delta_r[outlier_mask]
    outlier_rel_error = mass_range_delta_m_rel[outlier_mask]

    print(f"Number of outlier events: {np.sum(outlier_mask)}")

    # Get SSVs for outlier events
    outlier_indices = np.where(mass_mask)[0][outlier_mask]
    outlier_R_had1 = filtered_R_had1[outlier_indices]
    outlier_R_had = filtered_R_had[outlier_indices]
    outlier_f3 = filtered_f3[outlier_indices]
    outlier_R_eta = filtered_R_eta[outlier_indices]
    outlier_w_eta2 = filtered_w_eta2[outlier_indices]
    outlier_R_phi = filtered_R_phi[outlier_indices]
    outlier_w_stot = filtered_w_stot[outlier_indices]
    outlier_w_s3 = filtered_w_s3[outlier_indices]
    outlier_f_side = filtered_f_side[outlier_indices]
    outlier_dE_s = filtered_dE_s[outlier_indices]
    outlier_E_ratio = filtered_E_ratio[outlier_indices]
    outlier_f1 = filtered_f1[outlier_indices]
    
    # Get new variables for outlier events
    outlier_transformer_score = filtered_transformer_score[outlier_indices]
    outlier_delta_eta_daughters = filtered_delta_eta_daughters[outlier_indices]
    outlier_delta_phi_daughters = filtered_delta_phi_daughters[outlier_indices]

    # Get SSVs for well-reconstructed events (within 1σ) for comparison
    good_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) < 1 * std_rel_error
    good_indices = np.where(mass_mask)[0][good_mask]
    good_R_had1 = filtered_R_had1[good_indices]
    good_R_had = filtered_R_had[good_indices]
    good_f3 = filtered_f3[good_indices]
    good_R_eta = filtered_R_eta[good_indices]
    good_w_eta2 = filtered_w_eta2[good_indices]
    good_R_phi = filtered_R_phi[good_indices]
    good_w_stot = filtered_w_stot[good_indices]
    good_w_s3 = filtered_w_s3[good_indices]
    good_f_side = filtered_f_side[good_indices]
    good_dE_s = filtered_dE_s[good_indices]
    good_E_ratio = filtered_E_ratio[good_indices]
    good_f1 = filtered_f1[good_indices]
    good_delta_r = mass_range_delta_r[good_mask]
    
    # Get new variables for well-reconstructed events
    good_transformer_score = filtered_transformer_score[good_indices]
    good_delta_eta_daughters = filtered_delta_eta_daughters[good_indices]
    good_delta_phi_daughters = filtered_delta_phi_daughters[good_indices]

    print(f"Number of well-reconstructed events: {np.sum(good_mask)}")

    # Skip plotting if insufficient events in either category
    if np.sum(outlier_mask) < 5 or np.sum(good_mask) < 5:
        print(f"Insufficient events for meaningful comparison in {mass_range} GeV range, skipping plots...")
        continue

    # Create comprehensive plots - now with 4x4 grid to accommodate new variables
    fig, axes = plt.subplots(4, 4, figsize=(24, 20))
    fig.suptitle(f'Misreconstructed Events vs Well-Reconstructed Events {title_suffix}', fontsize=22, y=0.98)

    # Plot 1: ΔR_γγ comparison
    axes[0,0].hist(good_delta_r, bins=30, alpha=0.7, label=f'Good (|error| < 1σ)\nN={len(good_delta_r)}', density=True, color='blue')
    axes[0,0].hist(outlier_delta_r, bins=30, alpha=0.7, label=f'Outliers (|error| > 3σ)\nN={len(outlier_delta_r)}', density=True, color='red')
    axes[0,0].set_xlabel(r'$\Delta R_{\gamma\gamma}$')
    axes[0,0].set_ylabel('Normalized Events')
    axes[0,0].set_title(r'$\Delta R_{\gamma\gamma}$ Distribution')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Plot shower shape variables + new variables
    ssv_data = [
        (good_transformer_score, outlier_transformer_score, 'Transformer Score'),
        (good_delta_eta_daughters, outlier_delta_eta_daughters, r'$\Delta\eta$ (daughters)'),
        (good_delta_phi_daughters, outlier_delta_phi_daughters, r'$\Delta\phi$ (daughters)'),
        (good_R_had1, outlier_R_had1, 'R_had1'),
        (good_R_had, outlier_R_had, 'R_had'),
        (good_f3, outlier_f3, 'f3'),
        (good_R_eta, outlier_R_eta, 'R_eta'),
        (good_w_eta2, outlier_w_eta2, 'w_eta2'),
        (good_R_phi, outlier_R_phi, 'R_phi'),
        (good_w_stot, outlier_w_stot, 'w_stot'),
        (good_w_s3, outlier_w_s3, 'w_s3'),
        (good_f_side, outlier_f_side, 'f_side'),
        (good_dE_s, outlier_dE_s, 'dE_s'),
        (good_E_ratio, outlier_E_ratio, 'E_ratio'),
        (good_f1, outlier_f1, 'f1')
    ]

    # Plot remaining variables in the grid
    for i, (good_data, outlier_data, name) in enumerate(ssv_data):
        row = (i + 1) // 4
        col = (i + 1) % 4
        
        if row < 4:  # Make sure we don't exceed the subplot grid
            # Filter out NaN values for plotting
            good_data_clean = good_data[~np.isnan(good_data)]
            outlier_data_clean = outlier_data[~np.isnan(outlier_data)]
            
            if len(good_data_clean) > 0 and len(outlier_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            elif len(good_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
            elif len(outlier_data_clean) > 0:
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            
            axes[row, col].set_xlabel(name, fontsize=10)
            axes[row, col].set_ylabel('Normalized Events', fontsize=10)
            axes[row, col].set_title(f'{name}', fontsize=12)
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].tick_params(labelsize=8)
            if i == 0:  # Only show legend on first plot after ΔR
                axes[row, col].legend(fontsize=8)

    plt.subplots_adjust(hspace=0.2, wspace=0.15, top=0.94, bottom=0.05, left=0.05, right=0.95)
    
    # Save with mass range in filename
    filename_out = f'ssv_comparison_outliers_{mass_range.replace(" ", "_").replace("<", "lt").replace(">", "gt")}_GeV.png'
    plt.savefig(f'{PLOT_DIR}/{filename_out}')
    print(f"Saved plot: {filename_out}")
    
    if show_plots: 
        plt.show()
    else:
        plt.close()  # Close figure to save memory

exit()
axes[0,0].set_ylabel(r'Mean $\Delta(m_{\mathrm{reco}}, m_{\mathrm{truth}})/m_{\mathrm{truth}}$')

for mass_range in ['< 2', '> 2']:
    print(f"\nAnalyzing mass range: {mass_range} GeV")
    
    # Apply mass range filtering
    if mass_range == '< 2':
        # Focus on ALPs with truth mass less than 2 GeV
        mass_mask = filtered_mass < 2.0
        title_suffix = "(<2 GeV)"
    else:  # mass_range == '> 2'
        # Focus on ALPs with truth mass greater than 2 GeV for outlier analysis
        mass_mask = filtered_mass > 2.0
        title_suffix = "(>2 GeV)"
    
    mass_range_delta_r = delta_r_gammagamma[mass_mask]
    mass_range_delta_m_rel = delta_m_rel[mass_mask]
    mass_range_events = filtered_events[mass_mask]

    print(f"Number of events in {mass_range} GeV range: {np.sum(mass_mask)}")
    
    if np.sum(mass_mask) < 10:  # Skip if too few events
        print(f"Too few events in {mass_range} GeV range, skipping...")
        continue

    # Calculate mean and std of relative error in this mass range
    mean_rel_error = np.mean(mass_range_delta_m_rel)
    std_rel_error = np.std(mass_range_delta_m_rel)
    
    print(f"Mean relative error: {mean_rel_error:.4f}")
    print(f"Std relative error: {std_rel_error:.4f}")

    # Find outlier events (3σ away from mean)
    outlier_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) > 3 * std_rel_error
    outlier_delta_r = mass_range_delta_r[outlier_mask]
    outlier_rel_error = mass_range_delta_m_rel[outlier_mask]

    print(f"Number of outlier events: {np.sum(outlier_mask)}")

    # Get SSVs for outlier events
    outlier_indices = np.where(mass_mask)[0][outlier_mask]
    outlier_R_had1 = filtered_R_had1[outlier_indices]
    outlier_R_had = filtered_R_had[outlier_indices]
    outlier_f3 = filtered_f3[outlier_indices]
    outlier_R_eta = filtered_R_eta[outlier_indices]
    outlier_w_eta2 = filtered_w_eta2[outlier_indices]
    outlier_R_phi = filtered_R_phi[outlier_indices]
    outlier_w_stot = filtered_w_stot[outlier_indices]
    outlier_w_s3 = filtered_w_s3[outlier_indices]
    outlier_f_side = filtered_f_side[outlier_indices]
    outlier_dE_s = filtered_dE_s[outlier_indices]
    outlier_E_ratio = filtered_E_ratio[outlier_indices]
    outlier_f1 = filtered_f1[outlier_indices]
    
    # Get new variables for outlier events
    outlier_transformer_score = filtered_transformer_score[outlier_indices]
    outlier_delta_eta_daughters = filtered_delta_eta_daughters[outlier_indices]
    outlier_delta_phi_daughters = filtered_delta_phi_daughters[outlier_indices]

    # Get SSVs for well-reconstructed events (within 1σ) for comparison
    good_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) < 1 * std_rel_error
    good_indices = np.where(mass_mask)[0][good_mask]
    good_R_had1 = filtered_R_had1[good_indices]
    good_R_had = filtered_R_had[good_indices]
    good_f3 = filtered_f3[good_indices]
    good_R_eta = filtered_R_eta[good_indices]
    good_w_eta2 = filtered_w_eta2[good_indices]
    good_R_phi = filtered_R_phi[good_indices]
    good_w_stot = filtered_w_stot[good_indices]
    good_w_s3 = filtered_w_s3[good_indices]
    good_f_side = filtered_f_side[good_indices]
    good_dE_s = filtered_dE_s[good_indices]
    good_E_ratio = filtered_E_ratio[good_indices]
    good_f1 = filtered_f1[good_indices]
    good_delta_r = mass_range_delta_r[good_mask]
    
    # Get new variables for well-reconstructed events
    good_transformer_score = filtered_transformer_score[good_indices]
    good_delta_eta_daughters = filtered_delta_eta_daughters[good_indices]
    good_delta_phi_daughters = filtered_delta_phi_daughters[good_indices]

    print(f"Number of well-reconstructed events: {np.sum(good_mask)}")

    # Skip plotting if insufficient events in either category
    if np.sum(outlier_mask) < 5 or np.sum(good_mask) < 5:
        print(f"Insufficient events for meaningful comparison in {mass_range} GeV range, skipping plots...")
        continue

    # Create comprehensive plots - now with 4x4 grid to accommodate new variables
    fig, axes = plt.subplots(4, 4, figsize=(24, 20))
    fig.suptitle(f'Misreconstructed Events vs Well-Reconstructed Events {title_suffix}', fontsize=22, y=0.98)

    # Plot 1: ΔR_γγ comparison
    axes[0,0].hist(good_delta_r, bins=30, alpha=0.7, label=f'Good (|error| < 1σ)\nN={len(good_delta_r)}', density=True, color='blue')
    axes[0,0].hist(outlier_delta_r, bins=30, alpha=0.7, label=f'Outliers (|error| > 3σ)\nN={len(outlier_delta_r)}', density=True, color='red')
    axes[0,0].set_xlabel(r'$\Delta R_{\gamma\gamma}$')
    axes[0,0].set_ylabel('Normalized Events')
    axes[0,0].set_title(r'$\Delta R_{\gamma\gamma}$ Distribution')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Plot shower shape variables + new variables
    ssv_data = [
        (good_transformer_score, outlier_transformer_score, 'Transformer Score'),
        (good_delta_eta_daughters, outlier_delta_eta_daughters, r'$\Delta\eta$ (daughters)'),
        (good_delta_phi_daughters, outlier_delta_phi_daughters, r'$\Delta\phi$ (daughters)'),
        (good_R_had1, outlier_R_had1, 'R_had1'),
        (good_R_had, outlier_R_had, 'R_had'),
        (good_f3, outlier_f3, 'f3'),
        (good_R_eta, outlier_R_eta, 'R_eta'),
        (good_w_eta2, outlier_w_eta2, 'w_eta2'),
        (good_R_phi, outlier_R_phi, 'R_phi'),
        (good_w_stot, outlier_w_stot, 'w_stot'),
        (good_w_s3, outlier_w_s3, 'w_s3'),
        (good_f_side, outlier_f_side, 'f_side'),
        (good_dE_s, outlier_dE_s, 'dE_s'),
        (good_E_ratio, outlier_E_ratio, 'E_ratio'),
        (good_f1, outlier_f1, 'f1')
    ]

    # Plot remaining variables in the grid
    for i, (good_data, outlier_data, name) in enumerate(ssv_data):
        row = (i + 1) // 4
        col = (i + 1) % 4
        
        if row < 4:  # Make sure we don't exceed the subplot grid
            # Filter out NaN values for plotting
            good_data_clean = good_data[~np.isnan(good_data)]
            outlier_data_clean = outlier_data[~np.isnan(outlier_data)]
            
            if len(good_data_clean) > 0 and len(outlier_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            elif len(good_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
            elif len(outlier_data_clean) > 0:
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            
            axes[row, col].set_xlabel(name, fontsize=10)
            axes[row, col].set_ylabel('Normalized Events', fontsize=10)
            axes[row, col].set_title(f'{name}', fontsize=12)
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].tick_params(labelsize=8)
            if i == 0:  # Only show legend on first plot after ΔR
                axes[row, col].legend(fontsize=8)

    plt.subplots_adjust(hspace=0.2, wspace=0.15, top=0.94, bottom=0.05, left=0.05, right=0.95)
    
    # Save with mass range in filename
    filename_out = f'ssv_comparison_outliers_{mass_range.replace(" ", "_").replace("<", "lt").replace(">", "gt")}_GeV.png'
    plt.savefig(f'{PLOT_DIR}/{filename_out}')
    print(f"Saved plot: {filename_out}")
    
    if show_plots: 
        plt.show()
    else:
        plt.close()  # Close figure to save memory
        
axes[0,0].set_title(r'Relative Mass Bias vs $\Delta R_{\gamma\gamma}$')

for mass_range in ['< 2', '> 2']:
    print(f"\nAnalyzing mass range: {mass_range} GeV")
    
    # Apply mass range filtering
    if mass_range == '< 2':
        # Focus on ALPs with truth mass less than 2 GeV
        mass_mask = filtered_mass < 2.0
        title_suffix = "(<2 GeV)"
    else:  # mass_range == '> 2'
        # Focus on ALPs with truth mass greater than 2 GeV for outlier analysis
        mass_mask = filtered_mass > 2.0
        title_suffix = "(>2 GeV)"
    
    mass_range_delta_r = delta_r_gammagamma[mass_mask]
    mass_range_delta_m_rel = delta_m_rel[mass_mask]
    mass_range_events = filtered_events[mass_mask]

    print(f"Number of events in {mass_range} GeV range: {np.sum(mass_mask)}")
    
    if np.sum(mass_mask) < 10:  # Skip if too few events
        print(f"Too few events in {mass_range} GeV range, skipping...")
        continue

    # Calculate mean and std of relative error in this mass range
    mean_rel_error = np.mean(mass_range_delta_m_rel)
    std_rel_error = np.std(mass_range_delta_m_rel)
    
    print(f"Mean relative error: {mean_rel_error:.4f}")
    print(f"Std relative error: {std_rel_error:.4f}")

    # Find outlier events (3σ away from mean)
    outlier_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) > 3 * std_rel_error
    outlier_delta_r = mass_range_delta_r[outlier_mask]
    outlier_rel_error = mass_range_delta_m_rel[outlier_mask]

    print(f"Number of outlier events: {np.sum(outlier_mask)}")

    # Get SSVs for outlier events
    outlier_indices = np.where(mass_mask)[0][outlier_mask]
    outlier_R_had1 = filtered_R_had1[outlier_indices]
    outlier_R_had = filtered_R_had[outlier_indices]
    outlier_f3 = filtered_f3[outlier_indices]
    outlier_R_eta = filtered_R_eta[outlier_indices]
    outlier_w_eta2 = filtered_w_eta2[outlier_indices]
    outlier_R_phi = filtered_R_phi[outlier_indices]
    outlier_w_stot = filtered_w_stot[outlier_indices]
    outlier_w_s3 = filtered_w_s3[outlier_indices]
    outlier_f_side = filtered_f_side[outlier_indices]
    outlier_dE_s = filtered_dE_s[outlier_indices]
    outlier_E_ratio = filtered_E_ratio[outlier_indices]
    outlier_f1 = filtered_f1[outlier_indices]
    
    # Get new variables for outlier events
    outlier_transformer_score = filtered_transformer_score[outlier_indices]
    outlier_delta_eta_daughters = filtered_delta_eta_daughters[outlier_indices]
    outlier_delta_phi_daughters = filtered_delta_phi_daughters[outlier_indices]

    # Get SSVs for well-reconstructed events (within 1σ) for comparison
    good_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) < 1 * std_rel_error
    good_indices = np.where(mass_mask)[0][good_mask]
    good_R_had1 = filtered_R_had1[good_indices]
    good_R_had = filtered_R_had[good_indices]
    good_f3 = filtered_f3[good_indices]
    good_R_eta = filtered_R_eta[good_indices]
    good_w_eta2 = filtered_w_eta2[good_indices]
    good_R_phi = filtered_R_phi[good_indices]
    good_w_stot = filtered_w_stot[good_indices]
    good_w_s3 = filtered_w_s3[good_indices]
    good_f_side = filtered_f_side[good_indices]
    good_dE_s = filtered_dE_s[good_indices]
    good_E_ratio = filtered_E_ratio[good_indices]
    good_f1 = filtered_f1[good_indices]
    good_delta_r = mass_range_delta_r[good_mask]
    
    # Get new variables for well-reconstructed events
    good_transformer_score = filtered_transformer_score[good_indices]
    good_delta_eta_daughters = filtered_delta_eta_daughters[good_indices]
    good_delta_phi_daughters = filtered_delta_phi_daughters[good_indices]

    print(f"Number of well-reconstructed events: {np.sum(good_mask)}")

    # Skip plotting if insufficient events in either category
    if np.sum(outlier_mask) < 5 or np.sum(good_mask) < 5:
        print(f"Insufficient events for meaningful comparison in {mass_range} GeV range, skipping plots...")
        continue

    # Create comprehensive plots - now with 4x4 grid to accommodate new variables
    fig, axes = plt.subplots(4, 4, figsize=(24, 20))
    fig.suptitle(f'Misreconstructed Events vs Well-Reconstructed Events {title_suffix}', fontsize=22, y=0.98)

    # Plot 1: ΔR_γγ comparison
    axes[0,0].hist(good_delta_r, bins=30, alpha=0.7, label=f'Good (|error| < 1σ)\nN={len(good_delta_r)}', density=True, color='blue')
    axes[0,0].hist(outlier_delta_r, bins=30, alpha=0.7, label=f'Outliers (|error| > 3σ)\nN={len(outlier_delta_r)}', density=True, color='red')
    axes[0,0].set_xlabel(r'$\Delta R_{\gamma\gamma}$')
    axes[0,0].set_ylabel('Normalized Events')
    axes[0,0].set_title(r'$\Delta R_{\gamma\gamma}$ Distribution')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Plot shower shape variables + new variables
    ssv_data = [
        (good_transformer_score, outlier_transformer_score, 'Transformer Score'),
        (good_delta_eta_daughters, outlier_delta_eta_daughters, r'$\Delta\eta$ (daughters)'),
        (good_delta_phi_daughters, outlier_delta_phi_daughters, r'$\Delta\phi$ (daughters)'),
        (good_R_had1, outlier_R_had1, 'R_had1'),
        (good_R_had, outlier_R_had, 'R_had'),
        (good_f3, outlier_f3, 'f3'),
        (good_R_eta, outlier_R_eta, 'R_eta'),
        (good_w_eta2, outlier_w_eta2, 'w_eta2'),
        (good_R_phi, outlier_R_phi, 'R_phi'),
        (good_w_stot, outlier_w_stot, 'w_stot'),
        (good_w_s3, outlier_w_s3, 'w_s3'),
        (good_f_side, outlier_f_side, 'f_side'),
        (good_dE_s, outlier_dE_s, 'dE_s'),
        (good_E_ratio, outlier_E_ratio, 'E_ratio'),
        (good_f1, outlier_f1, 'f1')
    ]

    # Plot remaining variables in the grid
    for i, (good_data, outlier_data, name) in enumerate(ssv_data):
        row = (i + 1) // 4
        col = (i + 1) % 4
        
        if row < 4:  # Make sure we don't exceed the subplot grid
            # Filter out NaN values for plotting
            good_data_clean = good_data[~np.isnan(good_data)]
            outlier_data_clean = outlier_data[~np.isnan(outlier_data)]
            
            if len(good_data_clean) > 0 and len(outlier_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            elif len(good_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
            elif len(outlier_data_clean) > 0:
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            
            axes[row, col].set_xlabel(name, fontsize=10)
            axes[row, col].set_ylabel('Normalized Events', fontsize=10)
            axes[row, col].set_title(f'{name}', fontsize=12)
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].tick_params(labelsize=8)
            if i == 0:  # Only show legend on first plot after ΔR
                axes[row, col].legend(fontsize=8)

    plt.subplots_adjust(hspace=0.2, wspace=0.15, top=0.94, bottom=0.05, left=0.05, right=0.95)
    
    # Save with mass range in filename
    filename_out = f'ssv_comparison_outliers_{mass_range.replace(" ", "_").replace("<", "lt").replace(">", "gt")}_GeV.png'
    plt.savefig(f'{PLOT_DIR}/{filename_out}')
    print(f"Saved plot: {filename_out}")
    
    if show_plots: 
        plt.show()
    else:
        plt.close()  # Close figure to save memory)
axes[0,0].grid(True, alpha=0.3)

# Plot 2: Mean relative mass bias vs truth mass
axes[0,1].plot(mass_bin_centers, mean_delta_m_rel_vs_mass, 'go-', markersize=4)
axes[0,1].set_xlabel(r'Truth Mass [GeV]')
axes[0,1].set_ylabel(r'Mean $\Delta(m_{\mathrm{reco}}, m_{\mathrm{truth}})/m_{\mathrm{truth}}$')

for mass_range in ['< 2', '> 2']:
    print(f"\nAnalyzing mass range: {mass_range} GeV")
    
    # Apply mass range filtering
    if mass_range == '< 2':
        # Focus on ALPs with truth mass less than 2 GeV
        mass_mask = filtered_mass < 2.0
        title_suffix = "(<2 GeV)"
    else:  # mass_range == '> 2'
        # Focus on ALPs with truth mass greater than 2 GeV for outlier analysis
        mass_mask = filtered_mass > 2.0
        title_suffix = "(>2 GeV)"
    
    mass_range_delta_r = delta_r_gammagamma[mass_mask]
    mass_range_delta_m_rel = delta_m_rel[mass_mask]
    mass_range_events = filtered_events[mass_mask]

    print(f"Number of events in {mass_range} GeV range: {np.sum(mass_mask)}")
    
    if np.sum(mass_mask) < 10:  # Skip if too few events
        print(f"Too few events in {mass_range} GeV range, skipping...")
        continue

    # Calculate mean and std of relative error in this mass range
    mean_rel_error = np.mean(mass_range_delta_m_rel)
    std_rel_error = np.std(mass_range_delta_m_rel)
    
    print(f"Mean relative error: {mean_rel_error:.4f}")
    print(f"Std relative error: {std_rel_error:.4f}")

    # Find outlier events (3σ away from mean)
    outlier_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) > 3 * std_rel_error
    outlier_delta_r = mass_range_delta_r[outlier_mask]
    outlier_rel_error = mass_range_delta_m_rel[outlier_mask]

    print(f"Number of outlier events: {np.sum(outlier_mask)}")

    # Get SSVs for outlier events
    outlier_indices = np.where(mass_mask)[0][outlier_mask]
    outlier_R_had1 = filtered_R_had1[outlier_indices]
    outlier_R_had = filtered_R_had[outlier_indices]
    outlier_f3 = filtered_f3[outlier_indices]
    outlier_R_eta = filtered_R_eta[outlier_indices]
    outlier_w_eta2 = filtered_w_eta2[outlier_indices]
    outlier_R_phi = filtered_R_phi[outlier_indices]
    outlier_w_stot = filtered_w_stot[outlier_indices]
    outlier_w_s3 = filtered_w_s3[outlier_indices]
    outlier_f_side = filtered_f_side[outlier_indices]
    outlier_dE_s = filtered_dE_s[outlier_indices]
    outlier_E_ratio = filtered_E_ratio[outlier_indices]
    outlier_f1 = filtered_f1[outlier_indices]
    
    # Get new variables for outlier events
    outlier_transformer_score = filtered_transformer_score[outlier_indices]
    outlier_delta_eta_daughters = filtered_delta_eta_daughters[outlier_indices]
    outlier_delta_phi_daughters = filtered_delta_phi_daughters[outlier_indices]

    # Get SSVs for well-reconstructed events (within 1σ) for comparison
    good_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) < 1 * std_rel_error
    good_indices = np.where(mass_mask)[0][good_mask]
    good_R_had1 = filtered_R_had1[good_indices]
    good_R_had = filtered_R_had[good_indices]
    good_f3 = filtered_f3[good_indices]
    good_R_eta = filtered_R_eta[good_indices]
    good_w_eta2 = filtered_w_eta2[good_indices]
    good_R_phi = filtered_R_phi[good_indices]
    good_w_stot = filtered_w_stot[good_indices]
    good_w_s3 = filtered_w_s3[good_indices]
    good_f_side = filtered_f_side[good_indices]
    good_dE_s = filtered_dE_s[good_indices]
    good_E_ratio = filtered_E_ratio[good_indices]
    good_f1 = filtered_f1[good_indices]
    good_delta_r = mass_range_delta_r[good_mask]
    
    # Get new variables for well-reconstructed events
    good_transformer_score = filtered_transformer_score[good_indices]
    good_delta_eta_daughters = filtered_delta_eta_daughters[good_indices]
    good_delta_phi_daughters = filtered_delta_phi_daughters[good_indices]

    print(f"Number of well-reconstructed events: {np.sum(good_mask)}")

    # Skip plotting if insufficient events in either category
    if np.sum(outlier_mask) < 5 or np.sum(good_mask) < 5:
        print(f"Insufficient events for meaningful comparison in {mass_range} GeV range, skipping plots...")
        continue

    # Create comprehensive plots - now with 4x4 grid to accommodate new variables
    fig, axes = plt.subplots(4, 4, figsize=(24, 20))
    fig.suptitle(f'Misreconstructed Events vs Well-Reconstructed Events {title_suffix}', fontsize=22, y=0.98)

    # Plot 1: ΔR_γγ comparison
    axes[0,0].hist(good_delta_r, bins=30, alpha=0.7, label=f'Good (|error| < 1σ)\nN={len(good_delta_r)}', density=True, color='blue')
    axes[0,0].hist(outlier_delta_r, bins=30, alpha=0.7, label=f'Outliers (|error| > 3σ)\nN={len(outlier_delta_r)}', density=True, color='red')
    axes[0,0].set_xlabel(r'$\Delta R_{\gamma\gamma}$')
    axes[0,0].set_ylabel('Normalized Events')
    axes[0,0].set_title(r'$\Delta R_{\gamma\gamma}$ Distribution')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Plot shower shape variables + new variables
    ssv_data = [
        (good_transformer_score, outlier_transformer_score, 'Transformer Score'),
        (good_delta_eta_daughters, outlier_delta_eta_daughters, r'$\Delta\eta$ (daughters)'),
        (good_delta_phi_daughters, outlier_delta_phi_daughters, r'$\Delta\phi$ (daughters)'),
        (good_R_had1, outlier_R_had1, 'R_had1'),
        (good_R_had, outlier_R_had, 'R_had'),
        (good_f3, outlier_f3, 'f3'),
        (good_R_eta, outlier_R_eta, 'R_eta'),
        (good_w_eta2, outlier_w_eta2, 'w_eta2'),
        (good_R_phi, outlier_R_phi, 'R_phi'),
        (good_w_stot, outlier_w_stot, 'w_stot'),
        (good_w_s3, outlier_w_s3, 'w_s3'),
        (good_f_side, outlier_f_side, 'f_side'),
        (good_dE_s, outlier_dE_s, 'dE_s'),
        (good_E_ratio, outlier_E_ratio, 'E_ratio'),
        (good_f1, outlier_f1, 'f1')
    ]

    # Plot remaining variables in the grid
    for i, (good_data, outlier_data, name) in enumerate(ssv_data):
        row = (i + 1) // 4
        col = (i + 1) % 4
        
        if row < 4:  # Make sure we don't exceed the subplot grid
            # Filter out NaN values for plotting
            good_data_clean = good_data[~np.isnan(good_data)]
            outlier_data_clean = outlier_data[~np.isnan(outlier_data)]
            
            if len(good_data_clean) > 0 and len(outlier_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            elif len(good_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
            elif len(outlier_data_clean) > 0:
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            
            axes[row, col].set_xlabel(name, fontsize=10)
            axes[row, col].set_ylabel('Normalized Events', fontsize=10)
            axes[row, col].set_title(f'{name}', fontsize=12)
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].tick_params(labelsize=8)
            if i == 0:  # Only show legend on first plot after ΔR
                axes[row, col].legend(fontsize=8)

    plt.subplots_adjust(hspace=0.2, wspace=0.15, top=0.94, bottom=0.05, left=0.05, right=0.95)
    
    # Save with mass range in filename
    filename_out = f'ssv_comparison_outliers_{mass_range.replace(" ", "_").replace("<", "lt").replace(">", "gt")}_GeV.png'
    plt.savefig(f'{PLOT_DIR}/{filename_out}')
    print(f"Saved plot: {filename_out}")
    
    if show_plots: 
        plt.show()
    else:
        plt.close()  # Close figure to save memory)
axes[0,1].set_title(r'Relative Mass Bias vs Truth Mass')
axes[0,1].grid(True, alpha=0.3)

# Plot 3: Mean relative mass bias vs delta eta
axes[0,2].plot(delta_eta_bin_centers, mean_delta_m_rel_vs_deta, 'mo-', markersize=4)
axes[0,2].set_xlabel(r'$\Delta\eta$ (daughters)')
axes[0,2].set_ylabel(r'Mean $\Delta(m_{\mathrm{reco}}, m_{\mathrm{truth}})/m_{\mathrm{truth}}$')

for mass_range in ['< 2', '> 2']:
    print(f"\nAnalyzing mass range: {mass_range} GeV")
    
    # Apply mass range filtering
    if mass_range == '< 2':
        # Focus on ALPs with truth mass less than 2 GeV
        mass_mask = filtered_mass < 2.0
        title_suffix = "(<2 GeV)"
    else:  # mass_range == '> 2'
        # Focus on ALPs with truth mass greater than 2 GeV for outlier analysis
        mass_mask = filtered_mass > 2.0
        title_suffix = "(>2 GeV)"
    
    mass_range_delta_r = delta_r_gammagamma[mass_mask]
    mass_range_delta_m_rel = delta_m_rel[mass_mask]
    mass_range_events = filtered_events[mass_mask]

    print(f"Number of events in {mass_range} GeV range: {np.sum(mass_mask)}")
    
    if np.sum(mass_mask) < 10:  # Skip if too few events
        print(f"Too few events in {mass_range} GeV range, skipping...")
        continue

    # Calculate mean and std of relative error in this mass range
    mean_rel_error = np.mean(mass_range_delta_m_rel)
    std_rel_error = np.std(mass_range_delta_m_rel)
    
    print(f"Mean relative error: {mean_rel_error:.4f}")
    print(f"Std relative error: {std_rel_error:.4f}")

    # Find outlier events (3σ away from mean)
    outlier_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) > 3 * std_rel_error
    outlier_delta_r = mass_range_delta_r[outlier_mask]
    outlier_rel_error = mass_range_delta_m_rel[outlier_mask]

    print(f"Number of outlier events: {np.sum(outlier_mask)}")

    # Get SSVs for outlier events
    outlier_indices = np.where(mass_mask)[0][outlier_mask]
    outlier_R_had1 = filtered_R_had1[outlier_indices]
    outlier_R_had = filtered_R_had[outlier_indices]
    outlier_f3 = filtered_f3[outlier_indices]
    outlier_R_eta = filtered_R_eta[outlier_indices]
    outlier_w_eta2 = filtered_w_eta2[outlier_indices]
    outlier_R_phi = filtered_R_phi[outlier_indices]
    outlier_w_stot = filtered_w_stot[outlier_indices]
    outlier_w_s3 = filtered_w_s3[outlier_indices]
    outlier_f_side = filtered_f_side[outlier_indices]
    outlier_dE_s = filtered_dE_s[outlier_indices]
    outlier_E_ratio = filtered_E_ratio[outlier_indices]
    outlier_f1 = filtered_f1[outlier_indices]
    
    # Get new variables for outlier events
    outlier_transformer_score = filtered_transformer_score[outlier_indices]
    outlier_delta_eta_daughters = filtered_delta_eta_daughters[outlier_indices]
    outlier_delta_phi_daughters = filtered_delta_phi_daughters[outlier_indices]

    # Get SSVs for well-reconstructed events (within 1σ) for comparison
    good_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) < 1 * std_rel_error
    good_indices = np.where(mass_mask)[0][good_mask]
    good_R_had1 = filtered_R_had1[good_indices]
    good_R_had = filtered_R_had[good_indices]
    good_f3 = filtered_f3[good_indices]
    good_R_eta = filtered_R_eta[good_indices]
    good_w_eta2 = filtered_w_eta2[good_indices]
    good_R_phi = filtered_R_phi[good_indices]
    good_w_stot = filtered_w_stot[good_indices]
    good_w_s3 = filtered_w_s3[good_indices]
    good_f_side = filtered_f_side[good_indices]
    good_dE_s = filtered_dE_s[good_indices]
    good_E_ratio = filtered_E_ratio[good_indices]
    good_f1 = filtered_f1[good_indices]
    good_delta_r = mass_range_delta_r[good_mask]
    
    # Get new variables for well-reconstructed events
    good_transformer_score = filtered_transformer_score[good_indices]
    good_delta_eta_daughters = filtered_delta_eta_daughters[good_indices]
    good_delta_phi_daughters = filtered_delta_phi_daughters[good_indices]

    print(f"Number of well-reconstructed events: {np.sum(good_mask)}")

    # Skip plotting if insufficient events in either category
    if np.sum(outlier_mask) < 5 or np.sum(good_mask) < 5:
        print(f"Insufficient events for meaningful comparison in {mass_range} GeV range, skipping plots...")
        continue

    # Create comprehensive plots - now with 4x4 grid to accommodate new variables
    fig, axes = plt.subplots(4, 4, figsize=(24, 20))
    fig.suptitle(f'Misreconstructed Events vs Well-Reconstructed Events {title_suffix}', fontsize=22, y=0.98)

    # Plot 1: ΔR_γγ comparison
    axes[0,0].hist(good_delta_r, bins=30, alpha=0.7, label=f'Good (|error| < 1σ)\nN={len(good_delta_r)}', density=True, color='blue')
    axes[0,0].hist(outlier_delta_r, bins=30, alpha=0.7, label=f'Outliers (|error| > 3σ)\nN={len(outlier_delta_r)}', density=True, color='red')
    axes[0,0].set_xlabel(r'$\Delta R_{\gamma\gamma}$')
    axes[0,0].set_ylabel('Normalized Events')
    axes[0,0].set_title(r'$\Delta R_{\gamma\gamma}$ Distribution')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Plot shower shape variables + new variables
    ssv_data = [
        (good_transformer_score, outlier_transformer_score, 'Transformer Score'),
        (good_delta_eta_daughters, outlier_delta_eta_daughters, r'$\Delta\eta$ (daughters)'),
        (good_delta_phi_daughters, outlier_delta_phi_daughters, r'$\Delta\phi$ (daughters)'),
        (good_R_had1, outlier_R_had1, 'R_had1'),
        (good_R_had, outlier_R_had, 'R_had'),
        (good_f3, outlier_f3, 'f3'),
        (good_R_eta, outlier_R_eta, 'R_eta'),
        (good_w_eta2, outlier_w_eta2, 'w_eta2'),
        (good_R_phi, outlier_R_phi, 'R_phi'),
        (good_w_stot, outlier_w_stot, 'w_stot'),
        (good_w_s3, outlier_w_s3, 'w_s3'),
        (good_f_side, outlier_f_side, 'f_side'),
        (good_dE_s, outlier_dE_s, 'dE_s'),
        (good_E_ratio, outlier_E_ratio, 'E_ratio'),
        (good_f1, outlier_f1, 'f1')
    ]

    # Plot remaining variables in the grid
    for i, (good_data, outlier_data, name) in enumerate(ssv_data):
        row = (i + 1) // 4
        col = (i + 1) % 4
        
        if row < 4:  # Make sure we don't exceed the subplot grid
            # Filter out NaN values for plotting
            good_data_clean = good_data[~np.isnan(good_data)]
            outlier_data_clean = outlier_data[~np.isnan(outlier_data)]
            
            if len(good_data_clean) > 0 and len(outlier_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            elif len(good_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
            elif len(outlier_data_clean) > 0:
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            
            axes[row, col].set_xlabel(name, fontsize=10)
            axes[row, col].set_ylabel('Normalized Events', fontsize=10)
            axes[row, col].set_title(f'{name}', fontsize=12)
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].tick_params(labelsize=8)
            if i == 0:  # Only show legend on first plot after ΔR
                axes[row, col].legend(fontsize=8)

    plt.subplots_adjust(hspace=0.2, wspace=0.15, top=0.94, bottom=0.05, left=0.05, right=0.95)
    
    # Save with mass range in filename
    filename_out = f'ssv_comparison_outliers_{mass_range.replace(" ", "_").replace("<", "lt").replace(">", "gt")}_GeV.png'
    plt.savefig(f'{PLOT_DIR}/{filename_out}')
    print(f"Saved plot: {filename_out}")
    
    if show_plots: 
        plt.show()
    else:
        plt.close()  # Close figure to save memory)
axes[0,2].set_title(r'Relative Mass Bias vs $\Delta\eta$ (daughters)')
axes[0,2].grid(True, alpha=0.3)

# Bottom row: Absolute mass bias
# Plot 4: Mean absolute mass bias vs ΔR
axes[1,0].plot(delta_r_bin_centers, mean_delta_m_abs, 'ro-', markersize=4)
axes[1,0].set_xlabel(r'$\Delta R_{\gamma\gamma}$')

for mass_range in ['< 2', '> 2']:
    print(f"\nAnalyzing mass range: {mass_range} GeV")
    
    # Apply mass range filtering
    if mass_range == '< 2':
        # Focus on ALPs with truth mass less than 2 GeV
        mass_mask = filtered_mass < 2.0
        title_suffix = "(<2 GeV)"
    else:  # mass_range == '> 2'
        # Focus on ALPs with truth mass greater than 2 GeV for outlier analysis
        mass_mask = filtered_mass > 2.0
        title_suffix = "(>2 GeV)"
    
    mass_range_delta_r = delta_r_gammagamma[mass_mask]
    mass_range_delta_m_rel = delta_m_rel[mass_mask]
    mass_range_events = filtered_events[mass_mask]

    print(f"Number of events in {mass_range} GeV range: {np.sum(mass_mask)}")
    
    if np.sum(mass_mask) < 10:  # Skip if too few events
        print(f"Too few events in {mass_range} GeV range, skipping...")
        continue

    # Calculate mean and std of relative error in this mass range
    mean_rel_error = np.mean(mass_range_delta_m_rel)
    std_rel_error = np.std(mass_range_delta_m_rel)
    
    print(f"Mean relative error: {mean_rel_error:.4f}")
    print(f"Std relative error: {std_rel_error:.4f}")

    # Find outlier events (3σ away from mean)
    outlier_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) > 3 * std_rel_error
    outlier_delta_r = mass_range_delta_r[outlier_mask]
    outlier_rel_error = mass_range_delta_m_rel[outlier_mask]

    print(f"Number of outlier events: {np.sum(outlier_mask)}")

    # Get SSVs for outlier events
    outlier_indices = np.where(mass_mask)[0][outlier_mask]
    outlier_R_had1 = filtered_R_had1[outlier_indices]
    outlier_R_had = filtered_R_had[outlier_indices]
    outlier_f3 = filtered_f3[outlier_indices]
    outlier_R_eta = filtered_R_eta[outlier_indices]
    outlier_w_eta2 = filtered_w_eta2[outlier_indices]
    outlier_R_phi = filtered_R_phi[outlier_indices]
    outlier_w_stot = filtered_w_stot[outlier_indices]
    outlier_w_s3 = filtered_w_s3[outlier_indices]
    outlier_f_side = filtered_f_side[outlier_indices]
    outlier_dE_s = filtered_dE_s[outlier_indices]
    outlier_E_ratio = filtered_E_ratio[outlier_indices]
    outlier_f1 = filtered_f1[outlier_indices]
    
    # Get new variables for outlier events
    outlier_transformer_score = filtered_transformer_score[outlier_indices]
    outlier_delta_eta_daughters = filtered_delta_eta_daughters[outlier_indices]
    outlier_delta_phi_daughters = filtered_delta_phi_daughters[outlier_indices]

    # Get SSVs for well-reconstructed events (within 1σ) for comparison
    good_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) < 1 * std_rel_error
    good_indices = np.where(mass_mask)[0][good_mask]
    good_R_had1 = filtered_R_had1[good_indices]
    good_R_had = filtered_R_had[good_indices]
    good_f3 = filtered_f3[good_indices]
    good_R_eta = filtered_R_eta[good_indices]
    good_w_eta2 = filtered_w_eta2[good_indices]
    good_R_phi = filtered_R_phi[good_indices]
    good_w_stot = filtered_w_stot[good_indices]
    good_w_s3 = filtered_w_s3[good_indices]
    good_f_side = filtered_f_side[good_indices]
    good_dE_s = filtered_dE_s[good_indices]
    good_E_ratio = filtered_E_ratio[good_indices]
    good_f1 = filtered_f1[good_indices]
    good_delta_r = mass_range_delta_r[good_mask]
    
    # Get new variables for well-reconstructed events
    good_transformer_score = filtered_transformer_score[good_indices]
    good_delta_eta_daughters = filtered_delta_eta_daughters[good_indices]
    good_delta_phi_daughters = filtered_delta_phi_daughters[good_indices]

    print(f"Number of well-reconstructed events: {np.sum(good_mask)}")

    # Skip plotting if insufficient events in either category
    if np.sum(outlier_mask) < 5 or np.sum(good_mask) < 5:
        print(f"Insufficient events for meaningful comparison in {mass_range} GeV range, skipping plots...")
        continue

    # Create comprehensive plots - now with 4x4 grid to accommodate new variables
    fig, axes = plt.subplots(4, 4, figsize=(24, 20))
    fig.suptitle(f'Misreconstructed Events vs Well-Reconstructed Events {title_suffix}', fontsize=22, y=0.98)

    # Plot 1: ΔR_γγ comparison
    axes[0,0].hist(good_delta_r, bins=30, alpha=0.7, label=f'Good (|error| < 1σ)\nN={len(good_delta_r)}', density=True, color='blue')
    axes[0,0].hist(outlier_delta_r, bins=30, alpha=0.7, label=f'Outliers (|error| > 3σ)\nN={len(outlier_delta_r)}', density=True, color='red')
    axes[0,0].set_xlabel(r'$\Delta R_{\gamma\gamma}$')
    axes[0,0].set_ylabel('Normalized Events')
    axes[0,0].set_title(r'$\Delta R_{\gamma\gamma}$ Distribution')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Plot shower shape variables + new variables
    ssv_data = [
        (good_transformer_score, outlier_transformer_score, 'Transformer Score'),
        (good_delta_eta_daughters, outlier_delta_eta_daughters, r'$\Delta\eta$ (daughters)'),
        (good_delta_phi_daughters, outlier_delta_phi_daughters, r'$\Delta\phi$ (daughters)'),
        (good_R_had1, outlier_R_had1, 'R_had1'),
        (good_R_had, outlier_R_had, 'R_had'),
        (good_f3, outlier_f3, 'f3'),
        (good_R_eta, outlier_R_eta, 'R_eta'),
        (good_w_eta2, outlier_w_eta2, 'w_eta2'),
        (good_R_phi, outlier_R_phi, 'R_phi'),
        (good_w_stot, outlier_w_stot, 'w_stot'),
        (good_w_s3, outlier_w_s3, 'w_s3'),
        (good_f_side, outlier_f_side, 'f_side'),
        (good_dE_s, outlier_dE_s, 'dE_s'),
        (good_E_ratio, outlier_E_ratio, 'E_ratio'),
        (good_f1, outlier_f1, 'f1')
    ]

    # Plot remaining variables in the grid
    for i, (good_data, outlier_data, name) in enumerate(ssv_data):
        row = (i + 1) // 4
        col = (i + 1) % 4
        
        if row < 4:  # Make sure we don't exceed the subplot grid
            # Filter out NaN values for plotting
            good_data_clean = good_data[~np.isnan(good_data)]
            outlier_data_clean = outlier_data[~np.isnan(outlier_data)]
            
            if len(good_data_clean) > 0 and len(outlier_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            elif len(good_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
            elif len(outlier_data_clean) > 0:
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            
            axes[row, col].set_xlabel(name, fontsize=10)
            axes[row, col].set_ylabel('Normalized Events', fontsize=10)
            axes[row, col].set_title(f'{name}', fontsize=12)
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].tick_params(labelsize=8)
            if i == 0:  # Only show legend on first plot after ΔR
                axes[row, col].legend(fontsize=8)

    plt.subplots_adjust(hspace=0.2, wspace=0.15, top=0.94, bottom=0.05, left=0.05, right=0.95)
    
    # Save with mass range in filename
    filename_out = f'ssv_comparison_outliers_{mass_range.replace(" ", "_").replace("<", "lt").replace(">", "gt")}_GeV.png'
    plt.savefig(f'{PLOT_DIR}/{filename_out}')
    print(f"Saved plot: {filename_out}")
    
    if show_plots: 
        plt.show()
    else:
        plt.close()  # Close figure to save memory)
axes[1,0].set_ylabel(r'Mean $\Delta(m_{\mathrm{reco}}, m_{\mathrm{truth}})$ [GeV]')
axes[1,0].set_title(r'Absolute Mass Bias vs $\Delta R_{\gamma\gamma}$')

for mass_range in ['< 2', '> 2']:
    print(f"\nAnalyzing mass range: {mass_range} GeV")
    
    # Apply mass range filtering
    if mass_range == '< 2':
        # Focus on ALPs with truth mass less than 2 GeV
        mass_mask = filtered_mass < 2.0
        title_suffix = "(<2 GeV)"
    else:  # mass_range == '> 2'
        # Focus on ALPs with truth mass greater than 2 GeV for outlier analysis
        mass_mask = filtered_mass > 2.0
        title_suffix = "(>2 GeV)"
    
    mass_range_delta_r = delta_r_gammagamma[mass_mask]
    mass_range_delta_m_rel = delta_m_rel[mass_mask]
    mass_range_events = filtered_events[mass_mask]

    print(f"Number of events in {mass_range} GeV range: {np.sum(mass_mask)}")
    
    if np.sum(mass_mask) < 10:  # Skip if too few events
        print(f"Too few events in {mass_range} GeV range, skipping...")
        continue

    # Calculate mean and std of relative error in this mass range
    mean_rel_error = np.mean(mass_range_delta_m_rel)
    std_rel_error = np.std(mass_range_delta_m_rel)
    
    print(f"Mean relative error: {mean_rel_error:.4f}")
    print(f"Std relative error: {std_rel_error:.4f}")

    # Find outlier events (3σ away from mean)
    outlier_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) > 3 * std_rel_error
    outlier_delta_r = mass_range_delta_r[outlier_mask]
    outlier_rel_error = mass_range_delta_m_rel[outlier_mask]

    print(f"Number of outlier events: {np.sum(outlier_mask)}")

    # Get SSVs for outlier events
    outlier_indices = np.where(mass_mask)[0][outlier_mask]
    outlier_R_had1 = filtered_R_had1[outlier_indices]
    outlier_R_had = filtered_R_had[outlier_indices]
    outlier_f3 = filtered_f3[outlier_indices]
    outlier_R_eta = filtered_R_eta[outlier_indices]
    outlier_w_eta2 = filtered_w_eta2[outlier_indices]
    outlier_R_phi = filtered_R_phi[outlier_indices]
    outlier_w_stot = filtered_w_stot[outlier_indices]
    outlier_w_s3 = filtered_w_s3[outlier_indices]
    outlier_f_side = filtered_f_side[outlier_indices]
    outlier_dE_s = filtered_dE_s[outlier_indices]
    outlier_E_ratio = filtered_E_ratio[outlier_indices]
    outlier_f1 = filtered_f1[outlier_indices]
    
    # Get new variables for outlier events
    outlier_transformer_score = filtered_transformer_score[outlier_indices]
    outlier_delta_eta_daughters = filtered_delta_eta_daughters[outlier_indices]
    outlier_delta_phi_daughters = filtered_delta_phi_daughters[outlier_indices]

    # Get SSVs for well-reconstructed events (within 1σ) for comparison
    good_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) < 1 * std_rel_error
    good_indices = np.where(mass_mask)[0][good_mask]
    good_R_had1 = filtered_R_had1[good_indices]
    good_R_had = filtered_R_had[good_indices]
    good_f3 = filtered_f3[good_indices]
    good_R_eta = filtered_R_eta[good_indices]
    good_w_eta2 = filtered_w_eta2[good_indices]
    good_R_phi = filtered_R_phi[good_indices]
    good_w_stot = filtered_w_stot[good_indices]
    good_w_s3 = filtered_w_s3[good_indices]
    good_f_side = filtered_f_side[good_indices]
    good_dE_s = filtered_dE_s[good_indices]
    good_E_ratio = filtered_E_ratio[good_indices]
    good_f1 = filtered_f1[good_indices]
    good_delta_r = mass_range_delta_r[good_mask]
    
    # Get new variables for well-reconstructed events
    good_transformer_score = filtered_transformer_score[good_indices]
    good_delta_eta_daughters = filtered_delta_eta_daughters[good_indices]
    good_delta_phi_daughters = filtered_delta_phi_daughters[good_indices]

    print(f"Number of well-reconstructed events: {np.sum(good_mask)}")

    # Skip plotting if insufficient events in either category
    if np.sum(outlier_mask) < 5 or np.sum(good_mask) < 5:
        print(f"Insufficient events for meaningful comparison in {mass_range} GeV range, skipping plots...")
        continue

    # Create comprehensive plots - now with 4x4 grid to accommodate new variables
    fig, axes = plt.subplots(4, 4, figsize=(24, 20))
    fig.suptitle(f'Misreconstructed Events vs Well-Reconstructed Events {title_suffix}', fontsize=22, y=0.98)

    # Plot 1: ΔR_γγ comparison
    axes[0,0].hist(good_delta_r, bins=30, alpha=0.7, label=f'Good (|error| < 1σ)\nN={len(good_delta_r)}', density=True, color='blue')
    axes[0,0].hist(outlier_delta_r, bins=30, alpha=0.7, label=f'Outliers (|error| > 3σ)\nN={len(outlier_delta_r)}', density=True, color='red')
    axes[0,0].set_xlabel(r'$\Delta R_{\gamma\gamma}$')
    axes[0,0].set_ylabel('Normalized Events')
    axes[0,0].set_title(r'$\Delta R_{\gamma\gamma}$ Distribution')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Plot shower shape variables + new variables
    ssv_data = [
        (good_transformer_score, outlier_transformer_score, 'Transformer Score'),
        (good_delta_eta_daughters, outlier_delta_eta_daughters, r'$\Delta\eta$ (daughters)'),
        (good_delta_phi_daughters, outlier_delta_phi_daughters, r'$\Delta\phi$ (daughters)'),
        (good_R_had1, outlier_R_had1, 'R_had1'),
        (good_R_had, outlier_R_had, 'R_had'),
        (good_f3, outlier_f3, 'f3'),
        (good_R_eta, outlier_R_eta, 'R_eta'),
        (good_w_eta2, outlier_w_eta2, 'w_eta2'),
        (good_R_phi, outlier_R_phi, 'R_phi'),
        (good_w_stot, outlier_w_stot, 'w_stot'),
        (good_w_s3, outlier_w_s3, 'w_s3'),
        (good_f_side, outlier_f_side, 'f_side'),
        (good_dE_s, outlier_dE_s, 'dE_s'),
        (good_E_ratio, outlier_E_ratio, 'E_ratio'),
        (good_f1, outlier_f1, 'f1')
    ]

    # Plot remaining variables in the grid
    for i, (good_data, outlier_data, name) in enumerate(ssv_data):
        row = (i + 1) // 4
        col = (i + 1) % 4
        
        if row < 4:  # Make sure we don't exceed the subplot grid
            # Filter out NaN values for plotting
            good_data_clean = good_data[~np.isnan(good_data)]
            outlier_data_clean = outlier_data[~np.isnan(outlier_data)]
            
            if len(good_data_clean) > 0 and len(outlier_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            elif len(good_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
            elif len(outlier_data_clean) > 0:
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            
            axes[row, col].set_xlabel(name, fontsize=10)
            axes[row, col].set_ylabel('Normalized Events', fontsize=10)
            axes[row, col].set_title(f'{name}', fontsize=12)
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].tick_params(labelsize=8)
            if i == 0:  # Only show legend on first plot after ΔR
                axes[row, col].legend(fontsize=8)

    plt.subplots_adjust(hspace=0.2, wspace=0.15, top=0.94, bottom=0.05, left=0.05, right=0.95)
    
    # Save with mass range in filename
    filename_out = f'ssv_comparison_outliers_{mass_range.replace(" ", "_").replace("<", "lt").replace(">", "gt")}_GeV.png'
    plt.savefig(f'{PLOT_DIR}/{filename_out}')
    print(f"Saved plot: {filename_out}")
    
    if show_plots: 
        plt.show()
    else:
        plt.close()  # Close figure to save memory)
axes[1,0].grid(True, alpha=0.3)

# Plot 5: Mean absolute mass bias vs truth mass
axes[1,1].plot(mass_bin_centers, mean_delta_m_abs_vs_mass, 'co-', markersize=4)
axes[1,1].set_xlabel(r'Truth Mass [GeV]')
axes[1,1].set_ylabel(r'Mean $\Delta(m_{\mathrm{reco}}, m_{\mathrm{truth}})$ [GeV]')
axes[1,1].set_title(r'Absolute Mass Bias vs Truth Mass')
axes[1,1].grid(True, alpha=0.3)

# Plot 6: Mean absolute mass bias vs delta phi
axes[1,2].plot(delta_phi_bin_centers, mean_delta_m_abs_vs_dphi, 'yo-', markersize=4)
axes[1,2].set_xlabel(r'$\Delta\phi$ (daughters)')
axes[1,2].set_ylabel(r'Mean $\Delta(m_{\mathrm{reco}}, m_{\mathrm{truth}})$ [GeV]')
axes[1,2].set_title(r'Absolute Mass Bias vs $\Delta\phi$ (daughters)')
axes[1,2].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/comprehensive_mass_bias_analysis.png', dpi=300, bbox_inches='tight')
if show_plots: plt.show()

for mass_range in ['< 2', '> 2']:
    print(f"\nAnalyzing mass range: {mass_range} GeV")
    
    # Apply mass range filtering
    if mass_range == '< 2':
        # Focus on ALPs with truth mass less than 2 GeV
        mass_mask = filtered_mass < 2.0
        title_suffix = "(<2 GeV)"
    else:  # mass_range == '> 2'
        # Focus on ALPs with truth mass greater than 2 GeV for outlier analysis
        mass_mask = filtered_mass > 2.0
        title_suffix = "(>2 GeV)"
    
    mass_range_delta_r = delta_r_gammagamma[mass_mask]
    mass_range_delta_m_rel = delta_m_rel[mass_mask]
    mass_range_events = filtered_events[mass_mask]

    print(f"Number of events in {mass_range} GeV range: {np.sum(mass_mask)}")
    
    if np.sum(mass_mask) < 10:  # Skip if too few events
        print(f"Too few events in {mass_range} GeV range, skipping...")
        continue

    # Calculate mean and std of relative error in this mass range
    mean_rel_error = np.mean(mass_range_delta_m_rel)
    std_rel_error = np.std(mass_range_delta_m_rel)
    
    print(f"Mean relative error: {mean_rel_error:.4f}")
    print(f"Std relative error: {std_rel_error:.4f}")

    # Find outlier events (3σ away from mean)
    outlier_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) > 3 * std_rel_error
    outlier_delta_r = mass_range_delta_r[outlier_mask]
    outlier_rel_error = mass_range_delta_m_rel[outlier_mask]

    print(f"Number of outlier events: {np.sum(outlier_mask)}")

    # Get SSVs for outlier events
    outlier_indices = np.where(mass_mask)[0][outlier_mask]
    outlier_R_had1 = filtered_R_had1[outlier_indices]
    outlier_R_had = filtered_R_had[outlier_indices]
    outlier_f3 = filtered_f3[outlier_indices]
    outlier_R_eta = filtered_R_eta[outlier_indices]
    outlier_w_eta2 = filtered_w_eta2[outlier_indices]
    outlier_R_phi = filtered_R_phi[outlier_indices]
    outlier_w_stot = filtered_w_stot[outlier_indices]
    outlier_w_s3 = filtered_w_s3[outlier_indices]
    outlier_f_side = filtered_f_side[outlier_indices]
    outlier_dE_s = filtered_dE_s[outlier_indices]
    outlier_E_ratio = filtered_E_ratio[outlier_indices]
    outlier_f1 = filtered_f1[outlier_indices]
    
    # Get new variables for outlier events
    outlier_transformer_score = filtered_transformer_score[outlier_indices]
    outlier_delta_eta_daughters = filtered_delta_eta_daughters[outlier_indices]
    outlier_delta_phi_daughters = filtered_delta_phi_daughters[outlier_indices]

    # Get SSVs for well-reconstructed events (within 1σ) for comparison
    good_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) < 1 * std_rel_error
    good_indices = np.where(mass_mask)[0][good_mask]
    good_R_had1 = filtered_R_had1[good_indices]
    good_R_had = filtered_R_had[good_indices]
    good_f3 = filtered_f3[good_indices]
    good_R_eta = filtered_R_eta[good_indices]
    good_w_eta2 = filtered_w_eta2[good_indices]
    good_R_phi = filtered_R_phi[good_indices]
    good_w_stot = filtered_w_stot[good_indices]
    good_w_s3 = filtered_w_s3[good_indices]
    good_f_side = filtered_f_side[good_indices]
    good_dE_s = filtered_dE_s[good_indices]
    good_E_ratio = filtered_E_ratio[good_indices]
    good_f1 = filtered_f1[good_indices]
    good_delta_r = mass_range_delta_r[good_mask]
    
    # Get new variables for well-reconstructed events
    good_transformer_score = filtered_transformer_score[good_indices]
    good_delta_eta_daughters = filtered_delta_eta_daughters[good_indices]
    good_delta_phi_daughters = filtered_delta_phi_daughters[good_indices]

    print(f"Number of well-reconstructed events: {np.sum(good_mask)}")

    # Skip plotting if insufficient events in either category
    if np.sum(outlier_mask) < 5 or np.sum(good_mask) < 5:
        print(f"Insufficient events for meaningful comparison in {mass_range} GeV range, skipping plots...")
        continue

    # Create comprehensive plots - now with 4x4 grid to accommodate new variables
    fig, axes = plt.subplots(4, 4, figsize=(24, 20))
    fig.suptitle(f'Misreconstructed Events vs Well-Reconstructed Events {title_suffix}', fontsize=22, y=0.98)

    # Plot 1: ΔR_γγ comparison
    axes[0,0].hist(good_delta_r, bins=30, alpha=0.7, label=f'Good (|error| < 1σ)\nN={len(good_delta_r)}', density=True, color='blue')
    axes[0,0].hist(outlier_delta_r, bins=30, alpha=0.7, label=f'Outliers (|error| > 3σ)\nN={len(outlier_delta_r)}', density=True, color='red')
    axes[0,0].set_xlabel(r'$\Delta R_{\gamma\gamma}$')
    axes[0,0].set_ylabel('Normalized Events')
    axes[0,0].set_title(r'$\Delta R_{\gamma\gamma}$ Distribution')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Plot shower shape variables + new variables
    ssv_data = [
        (good_transformer_score, outlier_transformer_score, 'Transformer Score'),
        (good_delta_eta_daughters, outlier_delta_eta_daughters, r'$\Delta\eta$ (daughters)'),
        (good_delta_phi_daughters, outlier_delta_phi_daughters, r'$\Delta\phi$ (daughters)'),
        (good_R_had1, outlier_R_had1, 'R_had1'),
        (good_R_had, outlier_R_had, 'R_had'),
        (good_f3, outlier_f3, 'f3'),
        (good_R_eta, outlier_R_eta, 'R_eta'),
        (good_w_eta2, outlier_w_eta2, 'w_eta2'),
        (good_R_phi, outlier_R_phi, 'R_phi'),
        (good_w_stot, outlier_w_stot, 'w_stot'),
        (good_w_s3, outlier_w_s3, 'w_s3'),
        (good_f_side, outlier_f_side, 'f_side'),
        (good_dE_s, outlier_dE_s, 'dE_s'),
        (good_E_ratio, outlier_E_ratio, 'E_ratio'),
        (good_f1, outlier_f1, 'f1')
    ]

    # Plot remaining variables in the grid
    for i, (good_data, outlier_data, name) in enumerate(ssv_data):
        row = (i + 1) // 4
        col = (i + 1) % 4
        
        if row < 4:  # Make sure we don't exceed the subplot grid
            # Filter out NaN values for plotting
            good_data_clean = good_data[~np.isnan(good_data)]
            outlier_data_clean = outlier_data[~np.isnan(outlier_data)]
            
            if len(good_data_clean) > 0 and len(outlier_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            elif len(good_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
            elif len(outlier_data_clean) > 0:
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            
            axes[row, col].set_xlabel(name, fontsize=10)
            axes[row, col].set_ylabel('Normalized Events', fontsize=10)
            axes[row, col].set_title(f'{name}', fontsize=12)
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].tick_params(labelsize=8)
            if i == 0:  # Only show legend on first plot after ΔR
                axes[row, col].legend(fontsize=8)

    plt.subplots_adjust(hspace=0.2, wspace=0.15, top=0.94, bottom=0.05, left=0.05, right=0.95)
    
    # Save with mass range in filename
    filename_out = f'ssv_comparison_outliers_{mass_range.replace(" ", "_").replace("<", "lt").replace(">", "gt")}_GeV.png'
    plt.savefig(f'{PLOT_DIR}/{filename_out}')
    print(f"Saved plot: {filename_out}")
    
    if show_plots: 
        plt.show()
    else:
        plt.close()  # Close figure to save memory)
plt.ylabel('Normalized Events')
plt.title(r'$\Delta R_{\gamma\gamma}$ Distribution from ALP Decay')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(f'{PLOT_DIR}/deltaR_distribution.png')
if show_plots: plt.show()

for mass_range in ['< 2', '> 2']:
    print(f"\nAnalyzing mass range: {mass_range} GeV")
    
    # Apply mass range filtering
    if mass_range == '< 2':
        # Focus on ALPs with truth mass less than 2 GeV
        mass_mask = filtered_mass < 2.0
        title_suffix = "(<2 GeV)"
    else:  # mass_range == '> 2'
        # Focus on ALPs with truth mass greater than 2 GeV for outlier analysis
        mass_mask = filtered_mass > 2.0
        title_suffix = "(>2 GeV)"
    
    mass_range_delta_r = delta_r_gammagamma[mass_mask]
    mass_range_delta_m_rel = delta_m_rel[mass_mask]
    mass_range_events = filtered_events[mass_mask]

    print(f"Number of events in {mass_range} GeV range: {np.sum(mass_mask)}")
    
    if np.sum(mass_mask) < 10:  # Skip if too few events
        print(f"Too few events in {mass_range} GeV range, skipping...")
        continue

    # Calculate mean and std of relative error in this mass range
    mean_rel_error = np.mean(mass_range_delta_m_rel)
    std_rel_error = np.std(mass_range_delta_m_rel)
    
    print(f"Mean relative error: {mean_rel_error:.4f}")
    print(f"Std relative error: {std_rel_error:.4f}")

    # Find outlier events (3σ away from mean)
    outlier_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) > 3 * std_rel_error
    outlier_delta_r = mass_range_delta_r[outlier_mask]
    outlier_rel_error = mass_range_delta_m_rel[outlier_mask]

    print(f"Number of outlier events: {np.sum(outlier_mask)}")

    # Get SSVs for outlier events
    outlier_indices = np.where(mass_mask)[0][outlier_mask]
    outlier_R_had1 = filtered_R_had1[outlier_indices]
    outlier_R_had = filtered_R_had[outlier_indices]
    outlier_f3 = filtered_f3[outlier_indices]
    outlier_R_eta = filtered_R_eta[outlier_indices]
    outlier_w_eta2 = filtered_w_eta2[outlier_indices]
    outlier_R_phi = filtered_R_phi[outlier_indices]
    outlier_w_stot = filtered_w_stot[outlier_indices]
    outlier_w_s3 = filtered_w_s3[outlier_indices]
    outlier_f_side = filtered_f_side[outlier_indices]
    outlier_dE_s = filtered_dE_s[outlier_indices]
    outlier_E_ratio = filtered_E_ratio[outlier_indices]
    outlier_f1 = filtered_f1[outlier_indices]
    
    # Get new variables for outlier events
    outlier_transformer_score = filtered_transformer_score[outlier_indices]
    outlier_delta_eta_daughters = filtered_delta_eta_daughters[outlier_indices]
    outlier_delta_phi_daughters = filtered_delta_phi_daughters[outlier_indices]

    # Get SSVs for well-reconstructed events (within 1σ) for comparison
    good_mask = np.abs(mass_range_delta_m_rel - mean_rel_error) < 1 * std_rel_error
    good_indices = np.where(mass_mask)[0][good_mask]
    good_R_had1 = filtered_R_had1[good_indices]
    good_R_had = filtered_R_had[good_indices]
    good_f3 = filtered_f3[good_indices]
    good_R_eta = filtered_R_eta[good_indices]
    good_w_eta2 = filtered_w_eta2[good_indices]
    good_R_phi = filtered_R_phi[good_indices]
    good_w_stot = filtered_w_stot[good_indices]
    good_w_s3 = filtered_w_s3[good_indices]
    good_f_side = filtered_f_side[good_indices]
    good_dE_s = filtered_dE_s[good_indices]
    good_E_ratio = filtered_E_ratio[good_indices]
    good_f1 = filtered_f1[good_indices]
    good_delta_r = mass_range_delta_r[good_mask]
    
    # Get new variables for well-reconstructed events
    good_transformer_score = filtered_transformer_score[good_indices]
    good_delta_eta_daughters = filtered_delta_eta_daughters[good_indices]
    good_delta_phi_daughters = filtered_delta_phi_daughters[good_indices]

    print(f"Number of well-reconstructed events: {np.sum(good_mask)}")

    # Skip plotting if insufficient events in either category
    if np.sum(outlier_mask) < 5 or np.sum(good_mask) < 5:
        print(f"Insufficient events for meaningful comparison in {mass_range} GeV range, skipping plots...")
        continue

    # Create comprehensive plots - now with 4x4 grid to accommodate new variables
    fig, axes = plt.subplots(4, 4, figsize=(24, 20))
    fig.suptitle(f'Misreconstructed Events vs Well-Reconstructed Events {title_suffix}', fontsize=22, y=0.98)

    # Plot 1: ΔR_γγ comparison
    axes[0,0].hist(good_delta_r, bins=30, alpha=0.7, label=f'Good (|error| < 1σ)\nN={len(good_delta_r)}', density=True, color='blue')
    axes[0,0].hist(outlier_delta_r, bins=30, alpha=0.7, label=f'Outliers (|error| > 3σ)\nN={len(outlier_delta_r)}', density=True, color='red')
    axes[0,0].set_xlabel(r'$\Delta R_{\gamma\gamma}$')
    axes[0,0].set_ylabel('Normalized Events')
    axes[0,0].set_title(r'$\Delta R_{\gamma\gamma}$ Distribution')
    axes[0,0].legend()
    axes[0,0].grid(True, alpha=0.3)

    # Plot shower shape variables + new variables
    ssv_data = [
        (good_transformer_score, outlier_transformer_score, 'Transformer Score'),
        (good_delta_eta_daughters, outlier_delta_eta_daughters, r'$\Delta\eta$ (daughters)'),
        (good_delta_phi_daughters, outlier_delta_phi_daughters, r'$\Delta\phi$ (daughters)'),
        (good_R_had1, outlier_R_had1, 'R_had1'),
        (good_R_had, outlier_R_had, 'R_had'),
        (good_f3, outlier_f3, 'f3'),
        (good_R_eta, outlier_R_eta, 'R_eta'),
        (good_w_eta2, outlier_w_eta2, 'w_eta2'),
        (good_R_phi, outlier_R_phi, 'R_phi'),
        (good_w_stot, outlier_w_stot, 'w_stot'),
        (good_w_s3, outlier_w_s3, 'w_s3'),
        (good_f_side, outlier_f_side, 'f_side'),
        (good_dE_s, outlier_dE_s, 'dE_s'),
        (good_E_ratio, outlier_E_ratio, 'E_ratio'),
        (good_f1, outlier_f1, 'f1')
    ]

    # Plot remaining variables in the grid
    for i, (good_data, outlier_data, name) in enumerate(ssv_data):
        row = (i + 1) // 4
        col = (i + 1) % 4
        
        if row < 4:  # Make sure we don't exceed the subplot grid
            # Filter out NaN values for plotting
            good_data_clean = good_data[~np.isnan(good_data)]
            outlier_data_clean = outlier_data[~np.isnan(outlier_data)]
            
            if len(good_data_clean) > 0 and len(outlier_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            elif len(good_data_clean) > 0:
                axes[row, col].hist(good_data_clean, bins=30, alpha=0.7, label='Good', density=True, color='blue')
            elif len(outlier_data_clean) > 0:
                axes[row, col].hist(outlier_data_clean, bins=30, alpha=0.7, label='Outliers', density=True, color='red')
            
            axes[row, col].set_xlabel(name, fontsize=10)
            axes[row, col].set_ylabel('Normalized Events', fontsize=10)
            axes[row, col].set_title(f'{name}', fontsize=12)
            axes[row, col].grid(True, alpha=0.3)
            axes[row, col].tick_params(labelsize=8)
            if i == 0:  # Only show legend on first plot after ΔR
                axes[row, col].legend(fontsize=8)

    plt.subplots_adjust(hspace=0.2, wspace=0.15, top=0.94, bottom=0.05, left=0.05, right=0.95)
    
    # Save with mass range in filename
    filename_out = f'ssv_comparison_outliers_{mass_range.replace(" ", "_").replace("<", "lt").replace(">", "gt")}_GeV.png'
    plt.savefig(f'{PLOT_DIR}/{filename_out}')
    print(f"Saved plot: {filename_out}")
    
    if show_plots: 
        plt.show()
    else:
        plt.close()  # Close figure to save memory
