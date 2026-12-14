import os
import warnings
import numpy as np
import pandas as pd
import optuna
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.inspection import permutation_importance
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

from EDA import load_data, TARGETS, OUTDIR

warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)

SEED = 42
N_JOBS = -1
MODELS = ["XGBoost", "LightGBM", "CatBoost"]
TRIALS = {"XGBoost": 30, "LightGBM": 30, "CatBoost": 12}
USE_PHYSICS = True

MW_H2SO4 = 98.079
MW_H2O = 18.015
CONV_GLOBAL = 0.9967
CYAN, PURPLE, YELLOW = "#0CF7AF", "#D826F8", "#F7C53E"


def add_features(df):
    d = df.copy()
    d["air_dry"] = d["air_flow"] * (1 - d["air_humid"])
    d["water_total"] = d["water_flow"] + d["water3_flow"]
    d["water_per_so2"] = d["water_total"] / d["so2_flow"]
    d["air_per_so2"] = d["air_flow"] / d["so2_flow"]
    d["o2_per_so2"] = 0.21 * d["air_dry"] / d["so2_flow"]
    d["so2_mole_frac"] = d["so2_flow"] / (d["so2_flow"] + d["air_flow"])
    d["pressure_ratio"] = d["comp_P"] / 1.01325
    d["comp_work_proxy"] = (d["air_flow"] * (d["air_T"] + 273.15)
                            * (d["pressure_ratio"] ** 0.2857 - 1) / (d["comp_eff"] / 100))
    d["T_E_mean"] = d[["T_E01", "T_E02", "T_E03", "T_E05"]].mean(axis=1)
    d["T_E01_minus_E05"] = d["T_E01"] - d["T_E05"]
    if USE_PHYSICS:
        n_acid = CONV_GLOBAL * d["so2_flow"]
        excess_water = (d["water_total"] - n_acid).clip(lower=0)
        d["acid_wt_theory"] = 100 * n_acid * MW_H2SO4 / (n_acid * MW_H2SO4 + excess_water * MW_H2O)
    return d


def build_model(name, params):
    if name == "XGBoost":
        return XGBRegressor(**params, random_state=SEED, n_jobs=N_JOBS, tree_method="hist")
    if name == "LightGBM":
        return LGBMRegressor(**params, random_state=SEED, n_jobs=N_JOBS, verbose=-1)
    if name == "CatBoost":
        return CatBoostRegressor(**params, random_seed=SEED, thread_count=N_JOBS,
                                 verbose=0, allow_writing_files=False)
    raise ValueError(name)


def suggest_params(name, trial):
    if name == "XGBoost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 6),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
    if name == "LightGBM":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 100, 500, step=100),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 31),
            "min_child_samples": trial.suggest_int("min_child_samples", 3, 20),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
        }
    return {
        "iterations": trial.suggest_int("iterations", 100, 300, step=100),
        "learning_rate": trial.suggest_float("learning_rate", 0.05, 0.3, log=True),
        "depth": trial.suggest_int("depth", 3, 6),
        "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
    }


def make_objective(name, X, y):
    kf = KFold(n_splits=5, shuffle=True, random_state=SEED)

    def objective(trial):
        model = build_model(name, suggest_params(name, trial))
        return cross_val_score(model, X, y, cv=kf, scoring="r2").mean()

    return objective


def score(target, name, y_test, preds, cv_r2):
    return {
        "target": target,
        "model": name,
        "cv_r2": cv_r2,
        "test_r2": r2_score(y_test, preds),
        "test_mae": mean_absolute_error(y_test, preds),
        "test_rmse": float(np.sqrt(mean_squared_error(y_test, preds))),
    }


def save_fig(name):
    path = os.path.join(OUTDIR, name)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"figure enregistree : {path}")


def plot_importances(best, X_test):
    n = len(best)
    n_cols = 2
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(7 * n_cols, 5 * n_rows), constrained_layout=True)
    axes = np.atleast_1d(axes).flatten()
    for ax, (target, info) in zip(axes, best.items()):
        imp = permutation_importance(info["model"], X_test, info["y_test"],
                                     n_repeats=10, random_state=SEED, scoring="r2")
        s = pd.Series(imp.importances_mean, index=X_test.columns).sort_values().tail(10)
        ax.barh(s.index, s.values, color=PURPLE)
        ax.set_title(f"{target} ({info['name']})")
        ax.set_xlabel("baisse de R2 apres permutation")
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Importance des features (permutation, jeu de test)")
    save_fig("importance_permutation.png")


def plot_predictions(best):
    n = len(best)
    n_cols = 2
    n_rows = int(np.ceil(n / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(6 * n_cols, 5.5 * n_rows), constrained_layout=True)
    axes = np.atleast_1d(axes).flatten()
    for ax, (target, info) in zip(axes, best.items()):
        y_test, preds = info["y_test"], info["preds"]
        lo, hi = float(y_test.min()), float(y_test.max())
        ax.scatter(y_test, preds, s=14, alpha=0.7, color=PURPLE)
        ax.plot([lo, hi], [lo, hi], "--", color=YELLOW, linewidth=1.3)
        ax.set_xlabel("reel")
        ax.set_ylabel("predit")
        ax.set_title(f"{target} ({info['name']}) R2 = {info['test_r2']:.4f}")
        ax.grid(True, alpha=0.3)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("Predictions vs realite (jeu de test)")
    save_fig("predictions_vs_reel.png")


def plot_comparison(results):
    df = pd.DataFrame(results)
    colors = [CYAN, PURPLE, YELLOW]
    fig, axes = plt.subplots(1, 2, figsize=(14, 5), constrained_layout=True)
    r2 = df.pivot(index="target", columns="model", values="test_r2")
    r2.plot.bar(ax=axes[0], color=colors[:r2.shape[1]], rot=20)
    axes[0].set_ylim(max(0, float(df["test_r2"].min()) - 0.002), 1.0)
    axes[0].set_title("R2 sur le jeu de test")
    mae = df.pivot(index="target", columns="model", values="test_mae")
    mae.plot.bar(ax=axes[1], color=colors[:mae.shape[1]], rot=20)
    axes[1].set_yscale("log")
    axes[1].set_title("MAE sur le jeu de test (echelle log)")
    save_fig("comparaison_modeles.png")


def save_results(results):
    pd.DataFrame(results).to_csv(os.path.join(OUTDIR, "resultats_modeles.csv"), index=False)


def main():
    os.makedirs(OUTDIR, exist_ok=True)
    df = add_features(load_data())
    feature_cols = [c for c in df.columns if c not in TARGETS]
    X = df[feature_cols]
    X_train, X_test, y_train_all, y_test_all = train_test_split(
        X, df[TARGETS], test_size=0.2, random_state=SEED)

    results = []
    best = {}
    try:
        for target in TARGETS:
            y_train = y_train_all[target]
            y_test = y_test_all[target]
            best_cv = -np.inf
            for name in MODELS:
                study = optuna.create_study(direction="maximize",
                                            sampler=optuna.samplers.TPESampler(seed=SEED))
                study.optimize(make_objective(name, X_train, y_train), n_trials=TRIALS[name])
                model = build_model(name, study.best_params).fit(X_train, y_train)
                preds = model.predict(X_test)
                row = score(target, name, y_test, preds, study.best_value)
                results.append(row)
                save_results(results)
                print(f"{target:15s} {name:9s} cv_r2={row['cv_r2']:.4f} test_r2={row['test_r2']:.4f} "
                      f"mae={row['test_mae']:.4f} rmse={row['test_rmse']:.4f}")
                if study.best_value > best_cv:
                    best_cv = study.best_value
                    best[target] = {"name": name, "model": model, "preds": preds,
                                    "y_test": y_test, "test_r2": row["test_r2"]}
            joblib.dump({"model": best[target]["model"], "features": feature_cols},
                        os.path.join(OUTDIR, f"model_{target}.joblib"))
    except KeyboardInterrupt:
        print("interrompu : sauvegarde des resultats deja obtenus")

    if not results:
        return
    save_results(results)
    print(pd.DataFrame(results).round(4).to_string(index=False))
    plot_comparison(results)
    if best:
        plot_predictions(best)
        plot_importances(best, X_test)


if __name__ == "__main__":
    main()