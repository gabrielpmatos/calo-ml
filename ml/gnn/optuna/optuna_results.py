import optuna

def load_study_safe(study_name, storage):
    try:
        return optuna.load_study(study_name=study_name, storage=storage)
    except KeyError:
        print(f"Study {study_name} not found in {storage}")
        return None

def print_study_info(study, stage_name):
    if study is None:
        print(f"{stage_name}: No study found")
        return
    
    print(f"\n{stage_name}:")
    print(f"Number of trials: {len(study.trials)}")
    
    if len(study.trials) == 0:
        print("No trials found in study")
        return
    
    # Print best trial info
    try:
        best_trial = study.best_trial
        print(f"Best trial number: {best_trial.number}")
        print(f"Best trial value: {best_trial.value}")
        print(f"Best hyperparameters: {best_trial.params}")
    except ValueError as e:
        print(f"Could not get best trial: {e}")
    
    # Print all trial info
    print("\nAll trials:")
    for trial in study.trials:
        status = trial.state.name
        value = trial.value if trial.value is not None else "N/A"
        print(f"  Trial {trial.number}: {status}, Value: {value}")

def find_study_names(storage_url):
    """Find all study names in a storage"""
    try:
        import optuna.storages
        storage = optuna.storages.get_storage(storage_url)
        summaries = storage.get_all_study_summaries()
        return [s.study_name for s in summaries]
    except Exception as e:
        print(f"Could not get study names from {storage_url}: {e}")
        return []

# Auto-detect study names or use defaults
storage_1 = 'sqlite:///optuna_study_stage1.db'
storage_2 = 'sqlite:///optuna_study_stage2.db'

study_names_1 = find_study_names(storage_1)
study_names_2 = find_study_names(storage_2)

print(f"Found study names in stage1 DB: {study_names_1}")
print(f"Found study names in stage2 DB: {study_names_2}")

# Load studies - use first found name or default
study_name_1 = study_names_1[0] if study_names_1 else 'gnn_hp_stage1'
study_name_2 = study_names_2[0] if study_names_2 else 'gnn_hp_stage2'

# Load studies with correct study names
study_1 = load_study_safe(study_name_1, storage_1)
study_2 = load_study_safe(study_name_2, storage_2)

# Print information
print_study_info(study_1, "Stage 1")
print_study_info(study_2, "Stage 2")