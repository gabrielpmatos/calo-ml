import jinja2
import re
import glob
import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from sklearn.metrics import roc_curve, auc
from scipy.optimize import curve_fit
import argparse
import json
import shutil
from scipy.stats import truncnorm
from scipy.special import erf
import os

plot_dir = "plots"
sample_name = "calo_ml_LATEST"
project_directory = "/nevis/katya01/data/users/mbressan/calo-ml"

def write_configs():
    # Define the configurations, devices is optional and will default to 1
    configs = []

    configs.append({'name': 'calo_ml_LATEST','num_heads': 8, 'embed_factor': 8, 'num_encoder_layers': 1, 'out_dim': 128, 'dropout_rate': 0.06520929915365922, 'batch_size': 64, 'input_vars': 'some', 'log_mass': False, 'sample_name': "calo_ml_LATEST"})
    configs.append({'name': 'alp_gamma_50_300_GeV_hadd','num_heads': 8, 'embed_factor': 8, 'num_encoder_layers': 1, 'out_dim': 128, 'dropout_rate': 0.06520929915365922, 'batch_size': 64, 'input_vars': 'some', 'log_mass': False, 'sample_name': "alp_gamma_50_300_GeV_hadd"})
    
    #configs.append({'name': 'lin','num_heads': 8, 'embed_factor': 8, 'num_encoder_layers': 1, 'out_dim': 128, 'dropout_rate': 0.06520929915365922, 'batch_size': 64, 'input_vars': 'none', 'log_mass': False, 'sample_name': sample_name})
    #configs.append({'name': 'log','num_heads': 8, 'embed_factor': 8, 'num_encoder_layers': 1, 'out_dim': 128, 'dropout_rate': 0.06520929915365922, 'batch_size': 64, 'input_vars': 'none', 'log_mass': True, 'sample_name': sample_name})

    configs_dir = "configs"
    env = jinja2.Environment(loader=jinja2.FileSystemLoader("."))
    config_template = env.get_template("photon_jets_gnn_template.jinja.yaml")
    a = open("args.txt", "w")

    for config in configs:
        config_rendered = config_template.render(config)
        with open(f"{configs_dir}/photon_jets_gnn_{config['name']}.yaml", "w") as f:
            f.write(config_rendered)
        a.write(f"photon_jets_gnn_{config['name']}.yaml ")
        print(f"wrote to {configs_dir}/photon_jets_gnn_{config['name']}.yaml")

    a.close()

def fix_config_test(configs, excluded = [""]):

    for config in configs:
        if config not in excluded:
            config_yaml = f"{config}/config.yaml"
            with open(config_yaml, 'r') as file:
                yaml_content = file.read()

            new_path = f'{project_directory}/ml/gnn'
            updated_content = re.sub(r'/scratch/dir_\d+/logs/', new_path, yaml_content)

            config_local_path = f'{config}/config_local.yaml'
            with open(config_local_path, 'w') as file:
                print(f"wrote to {config_local_path}")
                file.write(updated_content)

def backup_json(config):
    src = f"{config}/performance_metric.json"
    dst = f"{config}/performance_metric_backup.json"
    print(f"backed up performance_metric.json for {config}")
    shutil.copy(src, dst)

def write_salt_test(configs, data_test_file_, excluded = [""]):

    with open("run_salt_test.sh" , "w") as f:
        for config in configs:
            if config not in excluded:
                f.write(f"salt test --config {project_directory}/ml/gnn/{config}/config_local.yaml --data.test_file {data_test_file} --force\n")
                backup_json(config)
    print("Wrote to run_salt_test.sh")
    
def get_model_name(config):
    return "_".join(config.split("_")[:-1]).removeprefix("logs/")

def get_model_label(config):
    if config=="logs/photon_jets_gnn_optuna_s3_t13_20250715-T111157":
        return "Optimal Trial"
        '''elif config=="logs/photon_jets_gnn_optuna_s2_t6_20250606-T110748":
        return "Stage 2"
        elif config=="logs/photon_jets_gnn_optuna_s1_t6_20250531-T182225":
        return "Stage 1"'''
    else:
        return get_model_name(config).replace("photon_jets_gnn_", "")

def plot_score(alps, gammas, config):
    print(f"Plotting score for {config}")
    fig, ax = plt.subplots()
    bins = np.linspace(0, 1, 50)
    colors = cm.Blues(np.linspace(0, 1, 11)[1:])
    model_name = get_model_name(config)
    model_label = get_model_label(config)

    for i, mass in enumerate(masses):
        if continuous_masses:
            if i == len(masses)-1:
                continue
            lo_mask = alps[mass_varn] >= masses[i]
            hi_mask = alps[mass_varn] <= masses[i+1]
            by_mass = alps[lo_mask*hi_mask]
            ax.hist(by_mass[f"{model_name}_palp"], bins=bins, histtype="step", color=colors[i], density=True, label=f"$m_a = {masses[i]}-{masses[i+1]}$ GeV")
        else:
            by_mass = alps[alps[mass_varn] == mass]
            if mass not in alps[mass_varn]:
                continue
            ax.hist(by_mass[f"{model_name}_palp"], bins=bins, histtype="step", color=colors[i], density=True, label=f"$m_a = {mass}$ GeV")

    ax.hist(gammas[f"{model_name}_palp"], bins=bins, histtype="step", label="$\gamma$", color="r", density=True)

    ax.set(yscale="log", xlabel="GNN Score", ylabel="Normalized Entries")
    ax.grid()
    plt.title(f"Classifier Score ({model_label})")
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.savefig(f"{plot_dir}/{model_name}/score.png", bbox_inches = "tight")
    plt.savefig(f"{plot_dir}/{model_name}/score.pdf", bbox_inches = "tight")
    plt.close()

def plot_roc_by_mass(alps, gammas, config):
    print(f"Plotting roc by mass for {config}")
    fig, ax = plt.subplots()
    bins = np.linspace(0, 1, 50)
    colors = cm.Blues(np.linspace(0, 1, 11)[1:])
    model_name = get_model_name(config)
    model_label = get_model_label(config)
    print(f"masses: {np.unique(alps[mass_varn])}")
    for i, mass in enumerate(masses):
        if continuous_masses:
            if i == len(masses)-1:
                continue
            lo_mask = alps[mass_varn] >= masses[i]
            hi_mask = alps[mass_varn] <= masses[i+1]
            by_mass = alps[lo_mask*hi_mask]
        else:
            by_mass = alps[alps[mass_varn] == mass]
        if len(by_mass) == 0:
            print(f"No events for mass {mass}")
            continue
        photons = np.random.choice(gammas, size=by_mass.shape[0])
        results = np.concatenate([by_mass, photons]) 
        fpr, tpr, thresholds = roc_curve(results["truth_label"], results[f"{model_name}_palp"])
        print(f"mass: {mass}, #events: {results.shape[0]}")
        #print_bkg_rej(0.80, fpr, tpr)
        #print_bkg_rej(0.95, fpr, tpr)
        #print_bkg_rej(0.90, fpr, tpr)
        #print_bkg_rej(0.95, fpr, tpr)
        print_bkg_rej(0.99, fpr, tpr)
        #print_bkg_rej(0.999, fpr, tpr) 
        roc_auc = auc(fpr, tpr)
        if continuous_masses:
            ax.plot(fpr, tpr, color=colors[i], label=f'$m_a = {masses[i]}-{masses[i+1]}$ GeV, AUC = {roc_auc:.3f}')
        else:
            ax.plot(fpr, tpr, color=colors[i], label=f'$m_a = {mass}$ GeV, AUC = {roc_auc:.3f}')

    ax.plot([0, 1], [0, 1], color='red', linestyle='--')
    ax.set(xlim=[0.0, 1.0], ylim=[0.0, 1.05], 
        xlabel="False Positive Rate", ylabel="True Positive Rate",
        title="Receiver Operating Characteristic (ROC) Curve")
    ax.legend(loc="lower right")
    ax.grid()
    plt.title(f"ROC Curve ({model_label})")
    plt.savefig(f"{plot_dir}/{model_name}/roc_by_mass.pdf")
    plt.savefig(f"{plot_dir}/{model_name}/roc_by_mass.png")
    plt.close()

def plot_sic(alps, gammas, config):
    """Plots the overall SIC curve (eff_s / sqrt(eff_b)) as a function of the classifier score cut."""
    print(f"Plotting overall SIC curve for {config}")
    fig, ax = plt.subplots()
    model_name = get_model_name(config)
    model_label = get_model_label(config)

    # Combine all signal (alps) and background (gammas)
    full_data = np.concatenate([alps, gammas])
    fpr, tpr, thresholds = roc_curve(full_data["truth_label"], full_data[f"{model_name}_palp"])

    # Prevent division by zero in SIC computation
    fpr = np.maximum(fpr, 1e-6)
    sic = tpr / np.sqrt(fpr)

    # Reverse arrays so that thresholds are in ascending order (lower score cuts first)
    thresholds = thresholds[::-1]
    sic = sic[::-1]

    ax.plot(thresholds, sic, color="k", label="All masses", linewidth=2)

    ax.set(xlabel="Classifier Score Cut", ylabel="SIC")
    ax.set_yscale("log")
    ax.grid()
    ax.legend(loc="best")

    plt.title(r"SIC = $\epsilon_e/\sqrt{\epsilon_b}$"+f" ({model_label})")
    plt.savefig(f"{plot_dir}/{model_name}/sic.pdf", bbox_inches="tight")
    plt.close()


def plot_sic_by_mass(alps, gammas, config):
    """Plots SIC curves for different mass values as a function of the classifier score cut."""
    print(f"Plotting SIC by mass for {config}")
    fig, ax = plt.subplots()
    colors = cm.Blues(np.linspace(0, 1, 11)[1:])
    model_name = get_model_name(config)
    model_label = get_model_label(config)

    for i, mass in enumerate(masses):
        if continuous_masses:
            if i == len(masses)-1:
                continue
            lo_mask = alps[mass_varn] >= masses[i]
            hi_mask = alps[mass_varn] <= masses[i+1]
            by_mass = alps[lo_mask*hi_mask]
        else:
            by_mass = alps[alps[mass_varn] == mass]
        if len(by_mass) == 0:
            continue
        photons = np.random.choice(gammas, size=by_mass.shape[0])  # Ensure equal sample sizes
        results = np.concatenate([by_mass, photons])
        fpr, tpr, thresholds = roc_curve(results["truth_label"], results[f"{model_name}_palp"])

        fpr = np.maximum(fpr, 1e-6)
        sic = tpr / np.sqrt(fpr)

        # Reverse arrays to have thresholds increasing from left to right
        thresholds = thresholds[::-1]
        sic = sic[::-1]

        if continuous_masses:
            ax.plot(thresholds, sic, color=colors[i], label=f'$m_a = {masses[i]}-{masses[i+1]}$ GeV', linewidth=1)
        else:
            ax.plot(thresholds, sic, color=colors[i], label=f'$m_a = {mass}$ GeV')

    ax.set(xlabel="Classifier Score Cut", ylabel="SIC")
    ax.set_yscale("log")
    ax.grid()
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))

    plt.title(r"SIC = $\epsilon_e/\sqrt{\epsilon_b}$ by mass"+f" ({model_label})")
    plt.savefig(f"{plot_dir}/{model_name}/sic_by_mass.pdf", bbox_inches="tight")
    plt.close()

def new_significance(n, b, sigma):
    """
    Computes the significance using the recommended formula.
    Returns Z > 0 when n >= b and Z < 0 when n < b.
    
    For n <= 0, returns 0 significance to avoid invalid log operations.
    """
    # Avoid division by zero issues
    b = np.maximum(b, 1e-6)
    sigma = np.maximum(sigma, 1e-6)
    
    # Handle the low count case: if n is 0 (or negative), return Z = 0
    if n <= 0:
        return 0.0

    # Calculate the ratio inside the log safely
    denominator = b**2 + n * sigma**2
    # If denominator is zero for some reason, protect against division by zero:
    if denominator <= 0:
        return 0.0
    ratio = (n * (b + sigma**2)) / denominator
    
    # Ensure the ratio is strictly positive before taking log.
    # If not, set it to a very small positive number.
    ratio = np.maximum(ratio, 1e-12)
    
    term1 = n * np.log(ratio)
    # Calculate term2; ensure its log argument is positive:
    arg = 1 + (sigma**2 * (n - b)) / (b * (b + sigma**2))
    arg = np.maximum(arg, 1e-12)
    term2 = (b**2 / sigma**2) * np.log(arg)
    
    diff = term1 - term2
    # Protect against negative values due to numerical issues:
    if diff < 0:
        Z = -np.sqrt(-2 * diff)
    else:
        Z = np.sqrt(2 * diff)
    return Z

def plot_significance(alps, gammas, config, debug=False):
    """
    Plots the significance (Z, computed using the new formula) as a function of the classifier score cut.
    Here, alps and gammas are assumed to be numpy arrays (or recarrays) that include a 'truth_label'
    and a classifier output column (e.g. '{model_name}_palp'). """

    print(f"Plotting overall significance curve for {config}")
    fig, ax = plt.subplots()
    model_name = get_model_name(config)
    model_label = get_model_label(config)   
    
    # Combine signal and background into one dataset for ROC computation.
    full_data = np.concatenate([alps, gammas])
    # Compute ROC curve: fpr and tpr are fractions.
    fpr, tpr, thresholds = roc_curve(full_data["truth_label"], full_data[f"{model_name}_palp"])
    
    # Reverse arrays so that thresholds are in ascending order (i.e. lower score cuts first)
    thresholds = thresholds[::-1]
    tpr = tpr[::-1]
    fpr = fpr[::-1]
    
    # Total number of events (or weights if your events are weighted)
    total_signal = len(alps)
    total_background = len(gammas)
    # Retrieve relative background uncertainty from config (default is 50%)
    rel_unc = 0.5
    
    count=0
    Z_vals = []
    for i, cut in enumerate(thresholds):
        # Effective event counts for signal and background for this cut:
        n = total_signal * tpr[i]
        b = total_background * fpr[i]

        rel_unc = 1.0
        # Avoid divide by zero when b is too small:
        if b > 1e-6:
            rel_unc = 1 / np.sqrt(b)

        if debug:
            count+=1
            if count%100==0:
                print(f"cut: {cut}, n={n} b={b} rel_unc={rel_unc}")

        sigma = rel_unc * b  # which should equal sqrt(b)
        sigma = rel_unc * b  # background uncertainty
        
        Z = new_significance(n, b, sigma)
        Z_vals.append(Z)
    
    ax.plot(thresholds, Z_vals, color="k", label="Significance", linewidth=2)
    ax.set_yscale("log")
    ax.set(xlabel="Classifier Score Cut", ylabel="Significance Z")
    ax.grid()
    ax.legend(loc="best")
    plt.title("Significance vs. Classifier Score Cut "+f"({model_label})")
    plt.savefig(f"{plot_dir}/{model_name}/significance.pdf", bbox_inches="tight")
    plt.close()

def print_bkg_rej(eff, fpr, tpr):
    order          = np.argsort(tpr)      # sort by signal-eff (TPR)
    tpr_sorted     = tpr[order]
    fpr_sorted     = fpr[order]
    fpr_at_eff  = np.interp(eff, tpr_sorted, fpr_sorted)   # linear interp
    bkg_rej     = 1.0 - fpr_at_eff                         #  = 1 – FPR
    reduced = 1/fpr_at_eff if fpr_at_eff > 0 else np.inf
    print(f"{eff*100:>5.1f}% sig eff  ⇒  "
          f"Bkg reduced by {reduced:0.2f}")

def plot_significance_by_mass(alps, gammas, config):
    """Plots significance curves for different mass values as a function of the classifier score cut."""
    print(f"Plotting significance by mass for {config}")
    fig, ax = plt.subplots()
    # Create a color map for the mass points
    colors = cm.Blues(np.linspace(0, 1, 11)[1:])
    model_name = get_model_name(config)
    model_label = get_model_label(config)
    
    # Get relative uncertainty on background from config (default 50% relative uncertainty)
    rel_unc = 0.5
    
    # Loop over the specified masses
    for i, mass in enumerate(masses):
        if continuous_masses:
            if i == len(masses)-1:
                continue
            lo_mask = alps[mass_varn] >= masses[i]
            hi_mask = alps[mass_varn] <= masses[i+1]
            by_mass = alps[lo_mask*hi_mask]

        else:
            by_mass = alps[alps[mass_varn] == mass]
        if len(by_mass) == 0:
            continue
        # Sample the same number of background events to match the signal sample size
        photons = np.random.choice(gammas, size=by_mass.shape[0], replace=False)
        # Combine into a single dataset for ROC calculation
        results = np.concatenate([by_mass, photons])
        
        # Compute ROC curve
        fpr, tpr, thresholds = roc_curve(results["truth_label"], results[f"{model_name}_palp"])
        
        # Reverse arrays so that thresholds are in ascending order (lower score cuts first)
        thresholds = thresholds[::-1]
        tpr = tpr[::-1]
        fpr = fpr[::-1]
        
        # Total effective event counts for this mass slice
        total_signal = by_mass.shape[0]
        total_background = photons.shape[0]
        
        # Compute significance for each threshold
        Z_vals = []
        for j, cut in enumerate(thresholds):
            # Effective counts from efficiencies:
            n = total_signal * tpr[j]
            b = total_background * fpr[j]
            sigma = rel_unc * b  # background uncertainty
            Z = new_significance(n, b, sigma)
            Z_vals.append(Z)
        
        if continuous_masses:
            ax.plot(thresholds, Z_vals, color=colors[i], label=f'$m_a = {masses[i]}-{masses[i+1]}$ GeV', linewidth=1)
        else:
            ax.plot(thresholds, Z_vals, color=colors[i], label=f'$m_a = {mass}$ GeV', linewidth=1)
    
    ax.set(xlabel="Classifier Score Cut", ylabel="Significance Z")
    ax.set_yscale("log")
    ax.grid()
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.title("Significance vs. Classifier Score Cut by Mass "+f"({model_label})")
    plt.savefig(f"{plot_dir}/{model_name}/significance_by_mass.pdf", bbox_inches="tight")
    ax.set_xlim(left=0.75)

    ymin, ymax = np.inf, -np.inf
    for line in ax.get_lines():
        xdata = line.get_xdata()
        ydata = line.get_ydata()
        mask = (xdata >= 0.75) & (ydata >= 0.1)
        if np.any(mask):
            ymin = min(ymin, np.nanmin(ydata[mask]))
            ymax = max(ymax, np.nanmax(ydata[mask]))

    if np.isfinite(ymin) and np.isfinite(ymax):
        ax.set_ylim(ymin/1.2, ymax*1.2)

    plt.savefig(f"{plot_dir}/{model_name}/significance_by_mass_zoomed.pdf", bbox_inches="tight")
    plt.close()

def plot_roc(jets, config):
    print(f"Plotting roc for {config}")
    fig, ax = plt.subplots()
    bins = np.linspace(0, 1, 50)
    model_name = get_model_name(config)
    model_label = get_model_label(config)

    fpr, tpr, thresholds = roc_curve(jets["truth_label"], jets[f"{model_name}_palp"])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color="b", label=f'AUC = {roc_auc:.3f}')

    ax.plot([0, 1], [0, 1], color='red', linestyle='--')
    ax.set(xlim=[0.0, 1.0], ylim=[0.0, 1.05], 
        xlabel="False Positive Rate", ylabel="True Positive Rate",
        title="Receiver Operating Characteristic (ROC) Curve")
    ax.legend(loc="lower right")
    ax.grid()
    plt.title(f"ROC Curve ({model_label})")
    plt.savefig(f"{plot_dir}/{model_name}/roc.pdf")
    plt.close()

def plot_loss_acc(config):
    # Initialize lists to store data
    epochs = []
    train_loss = []
    val_loss = []
    train_accuracy = []
    val_accuracy = []

    model_name = get_model_name(config)
    model_label = get_model_label(config)
    os.makedirs(f"{plot_dir}/{model_name}", exist_ok=True)
    filename = f"{config}/performance_metric.json"

    # Read and parse the file
    with open(filename, "r") as file:
        for line in file:
            record = json.loads(line)
            epochs.append(record["epoch"])
            train_loss.append(float(record["train_loss"]))
            val_loss.append(float(record["val_loss"]))
            train_accuracy.append(float(record["train_accuracy"]))
            val_accuracy.append(float(record["val_accuracy"]))

    # Plot 1: Train and Validation Loss vs. Epoch
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_loss, label="Train Loss")
    plt.plot(epochs, val_loss, label="Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Train and Validation Loss vs. Epoch" + f" ({model_label})")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{plot_dir}/{model_name}/loss.pdf")
    plt.clf()

    # Plot 2: Train and Validation Accuracy vs. Epoch
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_accuracy, label="Train Accuracy")
    plt.plot(epochs, val_accuracy, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Train and Validation Accuracy vs. Epoch" + f" ({model_label})")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{plot_dir}/{model_name}/acc.pdf")
    plt.clf()

    print(f'saved {model_name} loss/acc')

def sqrt_law(x, a, b):
    return a / np.sqrt(x) + b*x

def fit_sqrt(x_data, y_data):
    """Fits an exponential function to the given data."""
    # Initial guesses for a, b, c
    initial_guess = [0.1, 0.1]

    # Perform the curve fitting
    params, covariance = curve_fit(sqrt_law, x_data, y_data, p0=initial_guess)

    return params, covariance

def gaussian(x, amplitude, mean, stddev):
    # Add small epsilon to prevent division by zero
    eps = 1e-10
    stddev = np.maximum(stddev, eps)
    return amplitude * np.exp(-((x - mean) ** 2) / (2 * stddev ** 2))

def fit_gaussian(x_data, y_data, p0_initial=None):
    """Fits a Gaussian to the given data."""
    # Initial guesses for amplitude, mean, and stddev
    #initial_guess = [max(y_data), np.mean(x_data), np.std(x_data)]
    initial_guess = p0_initial

    # Perform the curve fitting
    try:
        params, covariance = curve_fit(gaussian, x_data, y_data, p0=initial_guess)
    except:
        print("Curve fitting failed, returning default parameters.")
        params = (0, 0, 0)
        covariance = np.zeros((3,3))

    return params, covariance

def plot_mass_variation(alps, gammas, config, palp_cut=0.8):
    model_name = get_model_name(config)
    model_label = get_model_label(config)
    fig, ax = plt.subplots()
    bins = np.linspace(-1, 1, 50)

    selected_alps = alps[(alps["particle_m"] > 0.01) & (alps["particle_m"] < 2.5) & (alps[f"{model_name}_palp"] > palp_cut)]
    entries, bins, _ = ax.hist((selected_alps[f"{model_name}_particle_m"]-selected_alps["particle_m"]) / (selected_alps["particle_m"]), bins=bins, histtype="step", color="b", density=True, label="ALP")
    #ax.hist(gammas[f"{model_name}_particle_m"], bins=bins, histtype="step", label="$\gamma$", color="g", density=True)

    x = 0.5*(bins[1:] + bins[:-1])
    y = entries
    params, covariance = fit_gaussian(x, y)
    _, mean, stddev = params
    gaus = gaussian(x, *params)

    ax.plot(x, gaus, ls="--", color="r", label=f"Gaussian Fit\n$\\mu = {mean:.3f}$\n$\\sigma = {stddev:.3f}$")

    ax.set(yscale="linear", xlabel="$m_{a, Reco} - m_{a, Truth}$", ylabel="Normalized Entries")
    ax.grid()
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.title(f"Mass Variation, palp>{palp_cut} ({model_label})")
    plt.savefig(f"{plot_dir}/{model_name}/mass_variation.pdf", bbox_inches = "tight")

def truncated_gaussian(x, amplitude, mean, stddev, lower_bound=-1, upper_bound=1):
    """
    Truncated Gaussian function - manual implementation for better stability
    """
    eps = 1e-10
    stddev = np.maximum(stddev, eps)
    
    # Standard Gaussian
    gaussian = np.exp(-0.5 * ((x - mean) / stddev) ** 2)
    
    # Normalization factor for truncation
    alpha = (lower_bound - mean) / stddev
    beta = (upper_bound - mean) / stddev
    Z = 0.5 * (erf(beta / np.sqrt(2)) - erf(alpha / np.sqrt(2)))
    Z = np.maximum(Z, eps)  # Avoid division by zero
    
    # Apply truncation mask
    mask = (x >= lower_bound) & (x <= upper_bound)
    result = np.zeros_like(x)
    result[mask] = amplitude * gaussian[mask] / (stddev * np.sqrt(2 * np.pi) * Z)
    
    return result

def fit_truncated_gaussian(x_data, y_data, bounds=(-1, 1), p0_initial=None):
    """
    Fits a truncated Gaussian to the given data.
    
    Parameters:
    -----------
    x_data : array-like
        X coordinates of data points
    y_data : array-like
        Y coordinates of data points  
    bounds : tuple
        (lower_bound, upper_bound) for truncation
    p0_initial : array-like, optional
        Initial parameter guesses [amplitude, mean, stddev]
    """
    
    if p0_initial is None:
        # Initial guesses: amplitude, mean, stddev
        initial_guess = [
            max(y_data),           # amplitude
            np.mean(x_data),       # mean
            np.std(x_data),        # stddev
        ]
    else:
        initial_guess = p0_initial
    
    param_bounds = (
        [0, bounds[0], 1e-6],      # lower bounds: positive amplitude, mean within range, positive stddev
        [np.inf, bounds[1], np.inf]  # upper bounds
    )
    
    def truncated_gaussian_wrapper(x, amplitude, mean, stddev):
        return truncated_gaussian(x, amplitude, mean, stddev, bounds[0], bounds[1])

    try:
        params, covariance = curve_fit(
            truncated_gaussian_wrapper, 
            x_data, 
            y_data, 
            p0=initial_guess,
            bounds=param_bounds,
            maxfev=5000
        )
    except Exception as e:
        print(f"Curve fitting failed: {e}")
        print("Returning default parameters.")
        params = (0, 0, 1)
        covariance = np.zeros((3, 3))
    
    return params, covariance

def plot_mass_variation_truncated(alps, gammas, config, palp_cut=0.8, truncation_bounds=(-1, 1)):
    """
    Modified plotting function with truncated Gaussian fit
    """
    model_name = get_model_name(config)
    model_label = get_model_label(config)
    fig, ax = plt.subplots()
    bins = np.linspace(-1, 1, 50)

    selected_alps = alps[
        (alps["particle_m"] > 0.01) & 
        (alps["particle_m"] < 2.5) & 
        (alps[f"{model_name}_palp"] > palp_cut)
    ]
    
    mass_diff = (selected_alps[f"{model_name}_particle_m"] - selected_alps["particle_m"]) / selected_alps["particle_m"]
    
    entries, bins, _ = ax.hist(
        mass_diff, 
        bins=bins, 
        histtype="step", 
        color="b", 
        density=True, 
        label="ALP"
    )

    # Prepare data for fitting
    x = 0.5 * (bins[1:] + bins[:-1])
    y = entries
    
    params, covariance = fit_truncated_gaussian(x, y, bounds=truncation_bounds)
    
    amplitude, mean, stddev = params
    
    x_smooth = np.linspace(truncation_bounds[0], truncation_bounds[1], 300)
    
    trunc_gaus = truncated_gaussian(x_smooth, amplitude, mean, stddev, -1, 1)
    
    param_errors = np.sqrt(np.diag(covariance))
    mean_err, stddev_err = param_errors[1], param_errors[2]
    
    ax.plot(
        x_smooth, 
        trunc_gaus, 
        ls="--", 
        color="r", 
        linewidth=2,
        label=f"Gaussian Fit\n$\\mu = {mean:.3f}$\n$\\sigma = {stddev:.3f}$"
    )

    ax.set(
        yscale="linear", 
        xlabel="$(m_{a, Reco} - m_{a, Truth})/m_{a, Truth}$", 
        ylabel="Normalized Entries"
    )
    ax.grid()
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.title(f"Mass Variation, palp>{palp_cut} ({model_label})")
    plt.savefig(f"{plot_dir}/{model_name}/mass_variation_truncated.pdf", bbox_inches="tight")
    
    return params, covariance

def quadrature(x, a, b):
    """Defines an exponential function."""
    return np.sqrt((a/x)**2 + b**2)

def fit_quadrature(x_data, y_data):
    """Fits an exponential function to the given data."""
    # Initial guesses for a, b, c
    initial_guess = [1, 1]

    # Perform the curve fitting
    params, covariance = curve_fit(quadrature, x_data, y_data, p0=initial_guess)

    return params, covariance

def plot_mean_resolution(alps, config, palp_cut=0.8):
    model_name = get_model_name(config)
    model_label = get_model_label(config)
    #mass_slices = np.arange(0.01, 2.51, 0.1)
    mass_slices = np.array(masses)
    bins = np.linspace(-1, 1, 50)
    m_mean = np.zeros(mass_slices.shape[0] - 1)
    m_res = np.zeros(mass_slices.shape[0] - 1)

    m_mean_err = np.zeros(mass_slices.shape[0] - 1)
    m_res_err = np.zeros(mass_slices.shape[0] - 1)

    for i, _ in enumerate(mass_slices[:-1]):
        low_m, high_m = mass_slices[i], mass_slices[i+1]
        by_mass = alps[(alps["particle_m"] > low_m) & (alps["particle_m"] < high_m)]
        by_mass = by_mass[by_mass[f"{model_name}_palp"] > palp_cut]
        entries, bins = np.histogram(by_mass[f"{model_name}_particle_m"] - by_mass["particle_m"], bins=bins)

        fig, ax = plt.subplots()

        x = 0.5*(bins[1:] + bins[:-1])
        y = entries

        p0_initial = [
            max(y),
            np.mean(by_mass[f"{model_name}_particle_m"] - by_mass["particle_m"]),
            np.std(by_mass[f"{model_name}_particle_m"] - by_mass["particle_m"])
        ]

        params, covariance = fit_gaussian(x, y, p0_initial)
        _, mean, stddev = params

        ax.hist(x, bins, weights=entries, edgecolor="k", label="$m_{a, Truth}$ = " + f"{round(low_m,2)} - {round(high_m,2)} GeV")
        label_string = \
            "Gaussian Fit\n" \
            + f"$\mu$ = {round(mean, 3)} $\pm$ {round(np.sqrt(covariance[1,1]),3)}\n" \
            + f"$\sigma$ = {round(stddev, 3)} $\pm$ {round(np.sqrt(covariance[2,2]),3)}" 
        
        ax.plot(x, gaussian(x, *params), color="r", ls="--", label=label_string)
        ax.grid()
        ax.legend()
        ax.set(xlabel="$\Delta(m_{a, Reco}, m_{a, Truth})$", ylabel="Entries")

        plt.title(f"Mass Resolution Fit ({model_label}) {round(low_m,2)} - {round(high_m,2)} GeV")
        plt.savefig(f"{plot_dir}/{model_name}/mass_res_fit_{round(low_m,2)}_{round(high_m,2)}".replace(".", "p") + ".png")
        plt.close()

        m_mean[i] = mean
        m_res[i] = stddev
        m_mean_err[i] = np.sqrt(covariance[1, 1])
        m_res_err[i] = np.sqrt(covariance[2, 2])

    fig, ax = plt.subplots()
    colors = cm.Blues(np.linspace(0, 1, 11)[1:])

    bin_centers = 0.5*(mass_slices[1:] + mass_slices[:-1])

    valid_res = m_res[m_res > 0]
    valid_x = bin_centers[m_res > 0]
    valid_res_err = m_res_err[m_res > 0]
    valid_mean_err = m_mean_err[m_res > 0]

    params, covariance = fit_quadrature(valid_x, valid_res / valid_x)
    #sqrt = sqrt_law(valid_x, *params)
    quad = quadrature(valid_x, *params)
    #exp = exponential(valid_x, *params)

    ax.errorbar(valid_x, valid_res / valid_x, yerr=valid_res_err / valid_x, fmt="o", markersize=4, capsize=2)
    ax.plot(valid_x, quad, ls="--", color="r")

    ax.plot(valid_x, quad, ls="--", color="r", label=r"Fit: $\frac{c_0}{m} \oplus c_1$" + 
            "\n" + f"$c_0$ = {round(params[0], 3)} $\pm$ {round(np.sqrt(covariance[0, 0]), 3)}" + \
            "\n" + f"$c_1$ = {round(params[1], 3)} $\pm$ {round(np.sqrt(covariance[1, 1]), 3)}")

    print("Mass resolution / m_truth")
    print(params)
    print(covariance)

    ax.grid()
    ax.set(xlabel="$m_{a}$ [GeV]", ylabel="$\sigma_{mass} / m_{a}$ ", yscale="linear", xscale="linear")
    ax.legend()
    plt.title("Mass Resolution / $m_{a}$" +f", palp>{palp_cut} ({model_label})")
    plt.savefig(f"{plot_dir}/{model_name}/mass_resolution_mtruth.png")
    plt.close()

    fig, ax = plt.subplots()
    colors = cm.Blues(np.linspace(0, 1, 11)[1:])

    bin_centers = 0.5*(mass_slices[1:] + mass_slices[:-1])

    valid_res = m_res[m_res > 0]
    valid_x = bin_centers[m_res > 0]
    valid_res_err = m_res_err[m_res > 0]
    valid_mean_err = m_mean_err[m_res > 0]

    params, covariance = fit_sqrt(valid_x, valid_res)
    sqrt = sqrt_law(valid_x, *params)
    #quad = quadrature(valid_x, *params)
    #exp = exponential(valid_x, *params)

    ax.errorbar(valid_x, valid_res, yerr=valid_res_err, fmt="o", markersize=4, capsize=2)
    #ax.plot(valid_x, sqrt*100, ls="--", color="r")
    """
    ax.plot(valid_x, exp*100, ls="--", color="r", label=r"$N\times\exp\left(a\times m_a - b\right) + d$" + 
            "\n" + f"$N$ = {round(params[0], 3)} $\pm$ {round(np.sqrt(covariance[0, 0]), 3)}" + 
            "\n" + f"$a$ = {round(params[1], 3)} $\pm$ {round(np.sqrt(covariance[1, 1]), 3)}" + 
            "\n" + f"$b$ = {round(params[2], 3)} $\pm$ {round(np.sqrt(covariance[2, 2]), 3)}" + 
            "\n" + f"$d$ = {round(params[3], 3)} $\pm$ {round(np.sqrt(covariance[3, 3]), 3)}")
    """
    print("Mass resolution")
    print(params)
    print(covariance)

    ax.grid()
    ax.set(xlabel="$m_{a}$ [GeV]", ylabel="$\sigma_{m}$ [GeV]", ylim=(0, 0.2))
    plt.title("Mass Resolution" + f", palp>{palp_cut} ({model_label})")
    plt.savefig(f"{plot_dir}/{model_name}/mass_resolution.png")
    plt.close()

    fig, ax = plt.subplots()
    bins = np.linspace(0, 2, 50)
    colors = cm.Blues(np.linspace(0, 1, 11)[1:])

    bin_centers = 0.5*(mass_slices[1:] + mass_slices[:-1])

    valid_mean = m_mean[m_res > 0]
    valid_x = bin_centers[m_res > 0]
    valid_mean_err = m_mean_err[m_res > 0]

    #params, covariance = fit_exponential(valid_x, valid_res)
    #exp = exponential(valid_x, *params)

    ax.errorbar(valid_x, valid_mean, yerr=valid_mean_err, fmt="o", markersize=4, capsize=2)
    ax.axhline(y=0, ls="--", color="r")
    #ax.plot(valid_x, exp, ls="--", color="r")

    ax.grid()
    ax.set(xlabel="$m_{a}$ [GeV]", ylabel=r"$\mu_{m}$", yscale="linear", ylim=(-0.2, 0.2))
    plt.title(f"Mean Mass, palp>{palp_cut} ({model_label})")
    plt.savefig(f"{plot_dir}/{model_name}/mean.png")

    return params, covariance

def overlay_rocs(configs):
    colors = ["r", "b", "g", "c", "m", "y", "k"]
    fig, ax = plt.subplots()
    for i, config in enumerate(configs):
        model_name = get_model_name(config)
        model_label = get_model_label(config)
        h5_names = glob.glob(f"{config}/ckpts/*.h5")
        if len(h5_names) != 1:
            print(f"Problem with h5s in {config}: h5 names = {h5_names}")
            exit()
        else:
            h5_name = h5_names[0]

        f = h5py.File(f"{project_directory}/ml/gnn/{h5_name}","r")
        jets = f.get("jets")[:]

        print(f"Plotting roc for {config}")

        fpr, tpr, thresholds = roc_curve(jets["truth_label"], jets[f"{model_name}_palp"])
        roc_auc = auc(fpr, tpr)
        ax.plot(fpr, tpr, color=colors[i], label=f'{model_label} (AUC = {roc_auc:.3f})', alpha=0.6, linewidth=1)

    ax.plot([0, 1], [0, 1], color='black', linestyle='--')
    ax.set(xlim=[0.0, 1.0], ylim=[0.0, 1.05], 
        xlabel="False Positive Rate", ylabel="True Positive Rate",
        title="Receiver Operating Characteristic (ROC) Curve")
    ax.legend(loc="lower right")
    ax.grid()
    plt.title(f"ROC Curves Overlayed")
    plt.savefig(f"{plot_dir}/rocs_overlayed.png")
    plt.close()

def make_plots(configs, excluded=[""]):

    for config in configs:
        if config not in excluded:
            model_name = get_model_name(config)
            os.makedirs(f"{plot_dir}/{model_name}", exist_ok=True)
            h5_names = glob.glob(f"{config}/ckpts/*.h5")
            if len(h5_names) != 1:
                print(f"Problem with h5s in {config}: h5 names = {h5_names}")
                exit()
            else:
                h5_name = h5_names[0]

            f = h5py.File(f"{project_directory}/ml/gnn/{h5_name}","r")

            jets = f.get("jets")[:]
            alps = jets[jets["truth_label"] == 1]
            gammas = jets[jets["truth_label"] == 0]
            
            plot_mean_resolution(alps, config)
            plot_mass_variation_truncated(alps, gammas, config)
            plot_mass_variation(alps, gammas, config)
            plot_roc_by_mass(alps, gammas, config)
            plot_roc(jets, config)
            plot_score(alps, gammas, config)
            #plot_significance_by_mass(alps, gammas, config)
            #plot_significance(alps, gammas, config)
            #plot_sic(alps, gammas, config)
            #plot_sic_by_mass(alps, gammas, config)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run selected functions on config files")
    parser.add_argument('-c','--write_configs', action='store_true', help='Write the config files')
    parser.add_argument('-s','--write_salt_test', action='store_true', help='Write the salt test script')
    parser.add_argument('-p','--make_plots', action='store_true', help='Make plots for the configs')
    parser.add_argument('-t','--plot_training_metrics', action='store_true', help='Plot loss and accuracy vs epoch')
    args = parser.parse_args()

    configs = []
    #configs += glob.glob("logs/photon_jets_gnn_new_*")
    #excluded = ["photon_jets_gnn_condor_test_20250204-T202419"]

    mass_varn = "particle_m"
    
    #configs += ["logs/photon_jets_gnn_optuna_s1_t6_20250531-T182225"]
    #configs += ["logs/photon_jets_gnn_optuna_s2_t6_20250606-T110748"]
    configs += ["logs/photon_jets_gnn_optuna_s3_t13_20250715-T111157"]
    masses = [0., 0.1, 0.2, 0.5, 1.0, 1.5, 2, 2.5]
    continuous_masses = True   
    data_test_file = f"{project_directory}/samples/hdf5/{sample_name}_TEST.h5"

    #overlay_rocs(configs)
    if args.write_configs:
        write_configs()
    if args.plot_training_metrics:
        for config in configs: plot_loss_acc(config)
    if args.write_salt_test:
        fix_config_test(configs)
        write_salt_test(configs, data_test_file)
    if args.make_plots:
        make_plots(configs)