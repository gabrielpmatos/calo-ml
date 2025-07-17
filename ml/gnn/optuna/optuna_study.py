import optuna
import os
import jinja2
import subprocess
import re
import yaml
import glob
import argparse
import time
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_or_load_study(STUDY_DB, study_name):
    # Use TPE sampler with multivariate optimization
    sampler = optuna.samplers.TPESampler(
        n_startup_trials=5,
        n_ei_candidates=24, 
        multivariate=True, 
        seed=42 
    )
    
    # Use median pruner to stop unpromising trials early
    pruner = optuna.pruners.MedianPruner(
        n_startup_trials=3,
        n_warmup_steps=5,
        interval_steps=1
    )
    
    return optuna.create_study(
        study_name=study_name,
        storage=STUDY_DB,
        direction="minimize",
        load_if_exists=True,
        sampler=sampler,
        pruner=pruner
    )
    
def render_config(params, study_postfix="", template_path="/nevis/katya01/data/users/mbressan/calo-ml/ml/gnn/photon_jets_gnn_template.jinja.yaml"):
    output_path = f"config{study_postfix}.yaml"
    with open(template_path, "r") as f:
        template = jinja2.Template(f.read())

    # Render template with trial-specific hyperparameters
    config_text = template.render(params)

    with open(output_path, "w") as f:
        f.write(config_text)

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

def run_training_with_pruning(params, trial, study_postfix=""):
    """Run training with intermediate pruning support."""
    start_time = time.time()
    process = subprocess.Popen(
        ["salt", "fit", "--config", f"config{study_postfix}.yaml", "--force"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1
    )

    output_dir = None
    epoch_count = 0
    
    for line in iter(process.stdout.readline, ""):
        print(line, end="")
        
        # Extract output directory
        match = re.search(r"Created output dir (.+)", line)
        if match:
            output_dir = match.group(1).strip()
        
        # Monitor validation loss during training for early pruning
        val_match = re.search(r"val_loss:\s*(\d+\.\d+)", line)
        if val_match and epoch_count < 20:  # Only prune in early epochs
            intermediate_loss = float(val_match.group(1))
            trial.report(intermediate_loss, epoch_count)
            epoch_count += 1
            
            # Check if trial should be pruned
            if trial.should_prune():
                process.terminate()
                raise optuna.TrialPruned()

    process.wait()
    
    if process.returncode != 0:
        raise RuntimeError(f"Training failed with return code {process.returncode}")
    
    training_time = time.time() - start_time
    params["training_time"] = round(training_time, 2)

    # Save hyperparameters
    if output_dir:
        with open(f"{output_dir}/hparams.yaml", "w") as f:
            yaml.dump(params, f, default_flow_style=False)

    return get_val_loss(output_dir)

# Objective function for Optuna
def staged_objective(trial, stage, mass_sel):
    """Multi-stage optimization focusing on different parameter groups."""
    
    base_params = {
        "name": f"optuna_s{stage}_t{trial.number}",
        "mass_sel": mass_sel,
        "sample_name": "calo_ml_LATEST",
    }
    
    if stage == 1:
        # Stage 1: Focus on learning rate and basic architecture
        params = {
            **base_params,
            "max_lr": trial.suggest_float("max_lr", 1e-4, 2e-3, log=True),
            "num_heads": trial.suggest_categorical("num_heads", [4, 8, 10]),
            "num_encoder_layers": trial.suggest_int("num_encoder_layers", 1, 3),
            # Fixed values for other parameters
            "embed_factor": 2,
            "out_dim": 64,
            "dropout_rate": 0.1,
            "batch_size": 128,
            "input_vars": "some",
            "regression_weight": 1.0,
        }
    
    elif stage == 2:
        # Stage 2: Architecture tuning with best LR from stage 1
        params = {
            **base_params,
            "max_lr": trial.study.user_attrs.get("best_lr", 0.0012515),  # Use best from stage 1
            "embed_factor": trial.suggest_categorical("embed_factor", [1, 2, 4]),
            "num_heads": trial.suggest_categorical("num_heads", [6, 8, 10]),
            "num_encoder_layers": trial.suggest_int("num_encoder_layers", 2, 4),
            "out_dim": trial.suggest_categorical("out_dim", [32, 64, 128]),
            "dropout_rate": trial.suggest_float("dropout_rate", 0.05, 0.3),
            # Fixed values
            "batch_size": 128,
            "input_vars": "some",
            "regression_weight": 1.0,
        }
    
    else:  # stage == 3
        # Stage 3: Fine-tuning task balance and features
        params = {
            **base_params,
            "max_lr": trial.study.user_attrs.get("best_lr", 0.0012515),
            "num_heads": trial.study.user_attrs.get("best_heads", 6),
            "embed_factor": trial.study.user_attrs.get("best_embed", 4),
            "num_encoder_layers": trial.study.user_attrs.get("best_layers", 3),
            "out_dim": trial.study.user_attrs.get("best_out_dim", 64),
            "dropout_rate": trial.study.user_attrs.get("best_dropout", 0.0612792),
            # Focus on these parameters
            "batch_size": trial.suggest_categorical("batch_size", [64, 128, 256]),
            "input_vars": trial.suggest_categorical("input_vars", ["none", "some", "all"]),
            "regression_weight": trial.suggest_float("regression_weight", 0.1, 5.0, log=True),
            "log_mass": trial.suggest_categorical("log_mass", [True, False]),
            "devices": 1,
        }
    
    return params

def main():
    argparser = argparse.ArgumentParser()
    argparser.add_argument("-m", "--mass_range", type=str, default="", help="Mass range for the study")
    argparser.add_argument("-n", "--num_trials", type=int, default=15, help="Number of trials per stage")
    argparser.add_argument("-s", "--stage", type=int, default=1, choices=[1, 2, 3], 
                         help="Optimization stage: 1=LR+basic, 2=architecture, 3=fine-tuning")
    argparser.add_argument("--continue_study", action="store_true", help="Continue existing study")
    args = argparser.parse_args()

    # Setup paths and study name
    study_postfix = f"_{args.mass_range}" if args.mass_range else ""
    mass_sel = f"{args.mass_range}/" if args.mass_range else ""
    study_name = f"gnn_hp_stage{args.stage}{study_postfix}"
    STUDY_DB = f"sqlite:///optuna_study_stage{args.stage}{study_postfix}.db"

    print(f"Running Stage {args.stage} optimization with {args.num_trials} trials...")
    
    # Create study
    study = create_or_load_study(STUDY_DB, study_name)
    
    # Define objective for this stage
    def objective(trial):
        params = staged_objective(trial, args.stage, mass_sel)
        render_config(params, study_postfix)
        logger.info(f"Trial {trial.number}: {params}")
        
        try:
            return run_training_with_pruning(params, trial, study_postfix)
        except optuna.TrialPruned:
            logger.info(f"Trial {trial.number} pruned")
            raise
        except Exception as e:
            logger.error(f"Trial {trial.number} failed: {e}")
            raise
    
    # Run optimization
    study.optimize(objective, n_trials=args.num_trials)
    
    # Save results
    os.makedirs("logs", exist_ok=True)
    with open(f"logs/best_hparams_stage{args.stage}{study_postfix}.yaml", "w") as f:
        yaml.dump(study.best_params, f, default_flow_style=False)
    
    # Store best parameters for next stage
    if args.stage == 1:
        study.set_user_attr("best_lr", study.best_params.get("max_lr"))
    elif args.stage == 2:
        for key in ["num_heads", "embed_factor", "num_encoder_layers", "out_dim", "dropout_rate"]:
            if key in study.best_params:
                study.set_user_attr(f"best_{key.split('_')[-1]}", study.best_params[key])
    
    # Print results
    print(f"\nStage {args.stage} completed!")
    print("Best hyperparameters:", study.best_params)
    print("Best validation loss:", study.best_value)
    
    # Print parameter importance
    try:
        importance = optuna.importance.get_param_importances(study)
        print("\nParameter importance:")
        for param, imp in sorted(importance.items(), key=lambda x: x[1], reverse=True):
            print(f"  {param}: {imp:.3f}")
    except Exception as e:
        logger.warning(f"Could not compute parameter importance: {e}")

if __name__ == "__main__":
    main()