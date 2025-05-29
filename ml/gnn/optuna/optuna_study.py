import optuna
import os
import jinja2
import subprocess
import re
import yaml
import glob
import argparse
import time


def create_or_load_study(STUDY_DB):
    """Creates a new Optuna study if none exists, otherwise loads the existing one."""
    return optuna.create_study(
        study_name="gnn_hp_tuning",  # Give the study a meaningful name
        storage=STUDY_DB,  # Store study in a database file
        direction="minimize",
        load_if_exists=True  # Load existing study instead of overwriting
    )

# Function to render Jinja2 template and save the YAML config
def render_config(params, study_postfix="", template_path="photon_jets_gnn_template.jinja.yaml"):
    output_path = f"config{study_postfix}.yaml"
    with open(template_path, "r") as f:
        template = jinja2.Template(f.read())

    # Render template with trial-specific hyperparameters
    config_text = template.render(params)

    with open(output_path, "w") as f:
        f.write(config_text)

# Function to extract best validation loss from the checkpoints
def get_val_loss(output_dir):
    ckpt_dir = os.path.join(output_dir, "ckpts")  # Path to checkpoint directory
    ckpt_files = glob.glob(f"{ckpt_dir}/*.ckpt")  # Get all checkpoint files

    if not ckpt_files:
        raise FileNotFoundError(f"No checkpoint files found in {ckpt_dir}")

    best_ckpt = None
    best_val_loss = float("inf")  # Initialize with a very high value

    for ckpt in ckpt_files:
        match = re.search(r"val_loss=(\d+\.\d+)", os.path.basename(ckpt))
        if match:
            val_loss = float(match.group(1))  # Convert to float
            if val_loss < best_val_loss:  # Track the lowest val_loss
                best_val_loss = val_loss
                best_ckpt = ckpt

    if best_ckpt is None:
        raise ValueError(f"Could not extract validation loss from checkpoint filenames in {ckpt_dir}.")

    return best_val_loss

# Function to run training in the salt Conda environment
def run_training(params, study_postfix=""):
    start_time = time.time()
    process = subprocess.Popen(
        ["salt", "fit", "--config", f"config{study_postfix}.yaml","--force"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1  # Line buffering to print logs in real time
    )

    output_dir = None 

    for line in iter(process.stdout.readline, ""):
        print(line, end="")  # Print logs in real-time

        # Extract created output directory path
        match = re.search(r"Created output dir (.+)", line)
        if match:
            output_dir = match.group(1).strip()
    
    process.wait()  # Wait for process to complete
    training_time = time.time() - start_time
    params["training_time"] = round(training_time, 2)

    with open(f"{output_dir}/hparams.yaml", "w") as f:
        yaml.dump(params, f, default_flow_style=False)

    return get_val_loss(output_dir)

# Objective function for Optuna
def objective(trial):
    # Define hyperparameter search space
    params = {
        "name": f"optuna_trial{study_postfix}_" + str(trial.number),
        "num_heads": trial.suggest_categorical("num_heads", [4, 6, 8]),
        "embed_factor": trial.suggest_categorical("embed_factor", [6, 8]),
        "num_encoder_layers": trial.suggest_int("num_encoder_layers", 1, 3),
        "out_dim": trial.suggest_categorical("out_dim", [64, 128]),
        "dropout_rate": trial.suggest_float("dropout_rate", 0.05, 0.1, log=True),
        "batch_size": trial.suggest_categorical("batch_size", [32, 64, 128]),
        "input_vars": trial.suggest_categorical("input_vars", ["some", "all", "none"]),
        "regression_weight": [0.5,1,1,5],
        "mass_sel" : mass_sel,
        # "accelerator": "cpu",
    }

    render_config(params,study_postfix)
    print("Running training with hyperparameters:", params)

    # Run training and return validation loss
    return run_training(params, study_postfix)



argparser = argparse.ArgumentParser()
argparser.add_argument("-m", "--mass_range", type=str, help="Mass range for the study")
argparser.add_argument("-n", "--num_trials", type=int, default=15, help="Number of trials to run")
args = argparser.parse_args()
mass_range = args.mass_range
n_trials = args.num_trials

study_postfix = ""
mass_sel = ""
if mass_range != "":
    study_postfix = f"_{mass_range}"
    mass_sel = f"{mass_range}/"
    
STUDY_DB = f"sqlite:///optuna_study{study_postfix}.db"

print(f"Running {n_trials} trials...")

# Run Bayesian Optimization
study = create_or_load_study(STUDY_DB)

study.optimize(objective, n_trials=n_trials)

with open(f"logs/best_hparams{study_postfix}.yaml", "w") as f:
    yaml.dump(study.best_params, f, default_flow_style=False)

# Print best hyperparameters 
print("Best hyperparameters found:", study.best_params)