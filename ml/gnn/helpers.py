import jinja2
import re
import glob
import h5py
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import cm
from sklearn.metrics import roc_curve, auc
import argparse
import json
import shutil

plot_dir = "plots"

def write_configs():
    # Define the configurations, devices is optional and will default to 1
    configs = []

    configs.append({'name': 'optimal','num_heads': 8, 'embed_factor': 8, 'num_encoder_layers': 1, 'out_dim': 128, 'dropout_rate': 0.06520929915365922, 'batch_size': 64, 'input_vars': 'none'})
    '''
    configs.append({"name": "xxxtiny", "num_encoder_layers":1 , "classification_hidden_layers" : [1], "regression_hidden_layers" : [1], "dense_hidden_layers" : [1], "input_vars": "some"})
    configs.append({"name": "smallonehead", "num_heads":1, "num_encoder_layers":1 , "classification_hidden_layers" : [2], "regression_hidden_layers" : [2], "dense_hidden_layers" : [2], "input_vars": "some"})
    configs.append({"name": "smalltwohead", "num_heads":2, "num_encoder_layers":1 , "classification_hidden_layers" : [2], "regression_hidden_layers" : [2], "dense_hidden_layers" : [2], "input_vars": "some"})
    configs.append({"name": "twohead",  "num_heads":2, "max_lr":1e-3, "input_vars": "some"})
    configs.append({"name": "onehead",  "num_heads":1, "max_lr":1e-3, "input_vars": "some"})

    
    configs.append({"name": "bad",  "num_heads":1, "max_lr":0.1, "input_vars": "some"})
    configs.append({"name": "xxtiny", "num_encoder_layers":1 , "classification_hidden_layers" : [2], "regression_hidden_layers" : [2], "dense_hidden_layers" : [2], "input_vars": "some"})
    
    configs.append({"name": "tiny", "classification_hidden_layers" : [3], "input_vars": "some"})
    configs.append({"name": "xtiny", "classification_hidden_layers" : [1], "input_vars": "some"})

    configs.append({"name": "small3D", "classification_hidden_layers" : [16,16,16]})
    configs.append({"name": "medium3D", "classification_hidden_layers" : [32,32,32]})
    configs.append({"name": "large3D", "classification_hidden_layers" : [64,64,64]})

    configs.append({"name": "small", "classification_hidden_layers" : [16]})
    configs.append({"name": "medium", "classification_hidden_layers" : [32]})
    configs.append({"name": "large", "classification_hidden_layers" : [64]})

    configs.append({"name": "increasing", "classification_hidden_layers" : [16,32,64]})
    configs.append({"name": "decreasing", "classification_hidden_layers" : [64,32,16]})'''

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

            #yaml_content = yaml_content.replace('gpu', 'cpu')
            yaml_content = yaml_content.replace('calo-ml', 'gnn-hpscan')
            new_path = '/nevis/katya01/data/users/mbressan/lepton-jets/gnn-hpscan/analysis/gnn'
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
        f.write("conda activate salt\n")
        for config in configs:
            if config not in excluded:
                f.write(f"salt test --config /nevis/katya01/data/users/mbressan/lepton-jets/gnn-hpscan/analysis/gnn/{config}/config_local.yaml --data.test_file {data_test_file} --force\n")
                backup_json(config)
    print("Wrote to run_salt_test.sh")
    
def get_model_name(config):
    return "_".join(config.split("_")[:-1]).removeprefix("logs/")

def plot_score(alps, gammas, config):
    print(f"Plotting score for {config}")
    fig, ax = plt.subplots()
    bins = np.linspace(0, 1, 50)
    colors = cm.Blues(np.linspace(0, 1, 11)[1:])
    model_name = get_model_name(config)

    for i, mass in enumerate(masses):
        if mass not in alps[mass_varn]:
            continue
        ax.hist(alps[f"{model_name}_palp"][alps[mass_varn] == mass], bins=bins, histtype="step", color=colors[i], density=True, label=f"$m_a = {mass}$ GeV")

    ax.hist(gammas[f"{model_name}_palp"], bins=bins, histtype="step", label="$\gamma$", color="r", density=True)

    ax.set(yscale="log", xlabel="GNN Score", ylabel="Normalized Entries")
    ax.grid()
    ax.legend(loc="center left", bbox_to_anchor=(1, 0.5))
    plt.savefig(f"{plot_dir}/{model_name}_score.pdf", bbox_inches = "tight")
    plt.close()

def plot_roc_by_mass(alps, gammas, config):
    print(f"Plotting roc by mass for {config}")
    fig, ax = plt.subplots()
    bins = np.linspace(0, 1, 50)
    colors = cm.Blues(np.linspace(0, 1, 11)[1:])
    model_name = get_model_name(config)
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
        print_bkg_rej(0.80, fpr, tpr)
        print_bkg_rej(0.95, fpr, tpr)
        print_bkg_rej(0.90, fpr, tpr)
        print_bkg_rej(0.95, fpr, tpr)
        print_bkg_rej(0.99, fpr, tpr)
        print_bkg_rej(0.999, fpr, tpr) 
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
    plt.savefig(f"{plot_dir}/{model_name}_roc_by_mass.pdf")
    plt.close()

def plot_sic(alps, gammas, config):
    """Plots the overall SIC curve (eff_s / sqrt(eff_b)) as a function of the classifier score cut."""
    print(f"Plotting overall SIC curve for {config}")
    fig, ax = plt.subplots()
    model_name = get_model_name(config)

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

    plt.title(r"SIC = $\epsilon_e/\sqrt{\epsilon_b}$")
    plt.savefig(f"{plot_dir}/{model_name}_sic.pdf", bbox_inches="tight")
    plt.close()


def plot_sic_by_mass(alps, gammas, config):
    """Plots SIC curves for different mass values as a function of the classifier score cut."""
    print(f"Plotting SIC by mass for {config}")
    fig, ax = plt.subplots()
    colors = cm.Blues(np.linspace(0, 1, 11)[1:])
    model_name = get_model_name(config)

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

    plt.title(r"SIC = $\epsilon_e/\sqrt{\epsilon_b}$ by mass")
    plt.savefig(f"{plot_dir}/{model_name}_sic_by_mass.pdf", bbox_inches="tight")
    plt.close()

import numpy as np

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
    plt.title("Significance vs. Classifier Score Cut")
    plt.savefig(f"{plot_dir}/{model_name}_significance.pdf", bbox_inches="tight")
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
    plt.title("Significance vs. Classifier Score Cut by Mass")
    plt.savefig(f"{plot_dir}/{model_name}_significance_by_mass.pdf", bbox_inches="tight")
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

    plt.savefig(f"{plot_dir}/{model_name}_significance_by_mass_zoomed.pdf", bbox_inches="tight")
    plt.close()

def plot_roc(jets, config):
    print(f"Plotting roc for {config}")
    fig, ax = plt.subplots()
    bins = np.linspace(0, 1, 50)
    model_name = get_model_name(config)

    fpr, tpr, thresholds = roc_curve(jets["truth_label"], jets[f"{model_name}_palp"])
    roc_auc = auc(fpr, tpr)
    ax.plot(fpr, tpr, color="b", label=f'AUC = {roc_auc:.3f}')

    ax.plot([0, 1], [0, 1], color='red', linestyle='--')
    ax.set(xlim=[0.0, 1.0], ylim=[0.0, 1.05], 
        xlabel="False Positive Rate", ylabel="True Positive Rate",
        title="Receiver Operating Characteristic (ROC) Curve")
    ax.legend(loc="lower right")
    ax.grid()
    plt.savefig(f"{plot_dir}/{model_name}_roc.pdf")
    plt.close()

def plot_loss_acc(config):
    # Initialize lists to store data
    epochs = []
    train_loss = []
    val_loss = []
    train_accuracy = []
    val_accuracy = []

    model_name = get_model_name(config)
    # Change the file name if needed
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
    plt.title("Train and Validation Loss vs. Epoch")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{plot_dir}/{model_name}_loss.pdf")
    plt.clf()

    # Plot 2: Train and Validation Accuracy vs. Epoch
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, train_accuracy, label="Train Accuracy")
    plt.plot(epochs, val_accuracy, label="Validation Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Train and Validation Accuracy vs. Epoch")
    plt.legend()
    plt.grid(True)
    plt.savefig(f"{plot_dir}/{model_name}_acc.pdf")
    plt.clf()

    print(f'saved {model_name} loss/acc')

def make_plots(configs, excluded=[""]):

    for config in configs:
        if config not in excluded:
            h5_names = glob.glob(f"{config}/ckpts/*.h5")
            if len(h5_names) != 1:
                print(f"Problem with h5s in {config}: h5 names = {h5_names}")
                exit()
            else:
                h5_name = h5_names[0]

            f = h5py.File(f"/nevis/katya01/data/users/mbressan/lepton-jets/gnn-hpscan/analysis/gnn/{h5_name}","r")

            jets = f.get("jets")[:]
            alps = jets[jets["truth_label"] == 1]
            gammas = jets[jets["truth_label"] == 0]
            
            plot_roc_by_mass(alps, gammas, config)
            continue
            plot_roc(jets, config)
            plot_score(alps, gammas, config)
            plot_significance_by_mass(alps, gammas, config)
            plot_significance(alps, gammas, config)
            plot_sic(alps, gammas, config)
            plot_sic_by_mass(alps, gammas, config)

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
    #configs = glob.glob("logs/photon_jets_gnn_optuna_trial_lo_35_*")
    #configs += glob.glob("logs/photon_jets_gnn_optuna_trial_hi_35_*")
    #configs += glob.glob("logs/photon_jets_gnn_optuna_trial_lolo_12_*")
    #configs += glob.glob("logs/photon_jets_gnn_optuna_trial_hihi_28_*")
    #configs = ["logs/photon_jets_gnn_optuna_trial_lo_2_20250311-T045523","logs/photon_jets_gnn_optuna_trial_hi_15_20250314-T091340","logs/photon_jets_gnn_optuna_trial_lolo_12_20250314-T215424","logs/photon_jets_gnn_optuna_trial_hihi_12_20250315-T215902"]

    mass_varn = "particle_m"
    
    configs += glob.glob("logs/photon_jets_gnn_new_*20250502-*") 
    masses = [0.01, 0.05, 0.1, 0.2, 0.5, 1.0, 1.5, 2, 2.5]
    continuous_masses = True   
    data_test_file = "/nevis/katya01/data/users/mbressan/lepton-jets/calo-ml/samples/hdf5/alp_gamma_50_300_GeV_TEST.h5"
    
    #configs += glob.glob("logs/photon_jets_gnn_new_*20250502-*") 
    #masses = [0.05, 0.1, 0.15, 0.2, 0.25, 0.5, 1.0, 1.5, 2, 2.5]
    #continuous_masses = True   
    #data_test_file = "/nevis/katya01/data/users/mbressan/lepton-jets/calo-ml/samples/hdf5/alp_gamma_50_100_GeV_TEST.h5"

    #configs += glob.glob("logs/photon_jets_gnn_optimal_*")
    #masses = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.1]
    #continuous_masses = False
    #data_test_file = "/nevis/katya01/data/users/mbressan/lepton-jets/gnn-hpscan/samples/hdf5/single_photon_alp_gnn_TEST.h5"

    print('configs:',configs)
    if args.write_configs:
        write_configs()
    if args.plot_training_metrics:
        for config in configs: plot_loss_acc(config)
    if args.write_salt_test:
        fix_config_test(configs)
        write_salt_test(configs, data_test_file)
    if args.make_plots:
        make_plots(configs)