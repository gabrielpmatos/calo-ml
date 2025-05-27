import optuna

def load_study_safe(study_name, storage):
    try:
        return optuna.load_study(study_name=study_name, storage=storage)
    except KeyError:
        print(f"Study {study_name} not found in {storage}")
        return None

def print_best(study):
    best_trial = study.best_trial
    print("Best trial number:", best_trial.number)
    print("Best trial value:", best_trial.value)
    print("Best hyperparameters:", best_trial.params)

study_hi = load_study_safe('gnn_hp_tuning', 'sqlite:///optuna_study_hi.db')
study_hihi = load_study_safe('gnn_hp_tuning', 'sqlite:///optuna_study_hihi.db')
study_lo = load_study_safe('gnn_hp_tuning', 'sqlite:///optuna_study_lo.db')
study_lolo = load_study_safe('gnn_hp_tuning', 'sqlite:///optuna_study_lolo.db')

print("lo")
print_best(study_lo)
print("hi")
print_best(study_hi)
print("lolo")
print_best(study_lolo)
print("hihi")
print_best(study_hihi)
