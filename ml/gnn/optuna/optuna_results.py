import sqlite3
import pandas as pd
import optuna
import os

def debug_stage3_database():
    """Debug the stage3 database to see what's wrong"""
    
    db_path = "optuna_study_stage3.db"
    
    if not os.path.exists(db_path):
        print(f"Database file not found: {db_path}")
        return
    
    print(f"Debugging database: {db_path}")
    print(f"File size: {os.path.getsize(db_path)} bytes")
    print("=" * 50)
    
    conn = sqlite3.connect(db_path)
    
    try:
        # Check all tables
        tables = pd.read_sql_query("SELECT name FROM sqlite_master WHERE type='table';", conn)
        print("Tables in database:")
        print(tables['name'].tolist())
        print()
        
        # Check studies table
        print("STUDIES TABLE:")
        studies_df = pd.read_sql_query("SELECT * FROM studies;", conn)
        print(f"Number of studies: {len(studies_df)}")
        if len(studies_df) > 0:
            print(studies_df)
        else:
            print("No studies found!")
        print()
        
        # Check trials table
        print("TRIALS TABLE:")
        try:
            trials_df = pd.read_sql_query("SELECT * FROM trials;", conn)
            print(f"Number of trials: {len(trials_df)}")
            if len(trials_df) > 0:
                print("First few trials:")
                print(trials_df.head())
                
                # Check trial states
                state_counts = trials_df['state'].value_counts()
                print(f"\nTrial states:")
                state_names = {0: 'Running', 1: 'Complete', 2: 'Pruned', 3: 'Failed'}
                for state, count in state_counts.items():
                    state_name = state_names.get(state, f"Unknown({state})")
                    print(f"  {state_name}: {count}")
            else:
                print("No trials found!")
        except Exception as e:
            print(f"Error reading trials: {e}")
        print()
        
        # Check trial_params table
        print("TRIAL_PARAMS TABLE:")
        try:
            params_df = pd.read_sql_query("SELECT * FROM trial_params LIMIT 10;", conn)
            print(f"Number of trial parameters: {len(params_df)}")
            if len(params_df) > 0:
                print("Sample parameters:")
                print(params_df)
        except Exception as e:
            print(f"Error reading trial_params: {e}")
        print()
        
        # Check trial_values table
        print("TRIAL_VALUES TABLE:")
        try:
            values_df = pd.read_sql_query("SELECT * FROM trial_values LIMIT 10;", conn)
            print(f"Number of trial values: {len(values_df)}")
            if len(values_df) > 0:
                print("Sample values:")
                print(values_df)
        except Exception as e:
            print(f"Error reading trial_values: {e}")
        print()
        
        # Try to find any data at all
        print("CHECKING ALL TABLES FOR DATA:")
        for table in tables['name']:
            try:
                count_query = f"SELECT COUNT(*) as count FROM {table};"
                count_result = pd.read_sql_query(count_query, conn)
                count = count_result.iloc[0]['count']
                print(f"  {table}: {count} rows")
                
                if count > 0 and count < 20:  # Show content of small tables
                    content = pd.read_sql_query(f"SELECT * FROM {table};", conn)
                    print(f"    Content:")
                    print(content.to_string(index=False))
                    print()
            except Exception as e:
                print(f"  {table}: Error - {e}")
        
        # Compare with working stage1 database
        print("\nCOMPARING WITH STAGE1:")
        stage1_path = "optuna_study_stage1.db"
        if os.path.exists(stage1_path):
            conn_stage1 = sqlite3.connect(stage1_path)
            try:
                stage1_studies = pd.read_sql_query("SELECT * FROM studies;", conn_stage1)
                stage1_trials = pd.read_sql_query("SELECT COUNT(*) as count FROM trials;", conn_stage1)
                print(f"Stage1 studies: {len(stage1_studies)}")
                print(f"Stage1 trials: {stage1_trials.iloc[0]['count']}")
                if len(stage1_studies) > 0:
                    print("Stage1 study names:")
                    for _, study in stage1_studies.iterrows():
                        print(f"  - {study['study_name']}")
            finally:
                conn_stage1.close()
        
    finally:
        conn.close()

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
    
    # Print hyperparameter importances
    try:
        if len([t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]) >= 2:
            importances = optuna.importance.get_param_importances(study)
            print(f"\nHyperparameter importances:")
            for param, importance in sorted(importances.items(), key=lambda x: x[1], reverse=True):
                print(f"  {param}: {importance:.4f}")
        else:
            print("\nNot enough completed trials to calculate hyperparameter importance")
    except Exception as e:
        print(f"Could not calculate hyperparameter importance: {e}")
    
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
storage_3 = 'sqlite:///optuna_study_stage3.db'

study_names_1 = find_study_names(storage_1)
study_names_2 = find_study_names(storage_2)
study_names_3 = find_study_names(storage_3)

#print(f"Found study names in stage1 DB: {study_names_1}")
#print(f"Found study names in stage2 DB: {study_names_2}")
print(f"Found study names in stage3 DB: {study_names_3}")

# Load studies - use first found name or default
study_name_1 = study_names_1[0] if study_names_1 else 'gnn_hp_stage1'
study_name_2 = study_names_2[0] if study_names_2 else 'gnn_hp_stage2'
study_name_3 = study_names_3[0] if study_names_3 else 'gnn_hp_stage3'

# Load studies with correct study names
study_1 = load_study_safe(study_name_1, storage_1)
study_2 = load_study_safe(study_name_2, storage_2)
study_3 = load_study_safe(study_name_3, storage_3)
# optuna_results.py


# Print information
print_study_info(study_1, "Stage 1")
print_study_info(study_2, "Stage 2")
print_study_info(study_3, "Stage 3")