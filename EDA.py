import os
import random
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

warnings.filterwarnings("ignore")

SEED = 42
DATA_CSV = r"C:\Users\pc\Desktop\production de l'acide sulfurique\data_final.csv"
OUTDIR = r"C:\Users\pc\Desktop\production de l'acide sulfurique\resultat"

FEATURES = ["so2_flow", "air_flow", "air_humid", "air_T", "comp_P", "comp_eff",
            "T_E01", "T_E02", "T_E03", "T_E05", "water_flow", "water3_flow", "T_hyd"]
TARGETS = ["acid_wt_H2SO4", "stack_SO2_ppm", "T_G-04", "compressor_kW"]
CYAN, PURPLE, YELLOW = "#0CF7AF", "#D826F8", "#F7C53E"
TARGET_COLORS = [CYAN, PURPLE, YELLOW, CYAN]

os.makedirs(OUTDIR, exist_ok=True)
random.seed(SEED)
np.random.seed(SEED)


def save_fig(name):
    path = os.path.join(OUTDIR, name)
    plt.savefig(path, dpi=130, bbox_inches="tight")
    plt.close()
    print(f"figure enregistree : {path}")


def load_data():
    df = pd.read_csv(DATA_CSV)
    missing = [c for c in FEATURES + TARGETS if c not in df.columns]
    if missing:
        raise SystemExit(f"Colonnes absentes du CSV : {missing}")
    df = df[FEATURES + TARGETS].apply(pd.to_numeric, errors="coerce")
    df = df.dropna().drop_duplicates().reset_index(drop=True)
    return df


def summary(df):
    table = pd.DataFrame({
        "nunique": df.nunique(),
        "mean": df.mean(),
        "std": df.std(),
        "min": df.min(),
        "max": df.max(),
    })
    print(f"lignes : {len(df)}")
    print(table.round(4).to_string())
    constant = [c for c in df.columns if df[c].nunique() <= 1]
    if constant:
        print(f"colonnes constantes : {constant}")


def plot_targets(df):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), constrained_layout=True)
    for ax, t, color in zip(axes.flatten(), TARGETS, TARGET_COLORS):
        sns.histplot(df[t], kde=True, color=color, ax=ax)
        ax.set_title(f"distribution de {t}")
        ax.grid(True, alpha=0.3)
    save_fig("eda_targets.png")


def plot_features(df):
    n_cols = 4
    n_rows = int(np.ceil(len(FEATURES) / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 3 * n_rows), constrained_layout=True)
    axes = axes.flatten()
    for ax, f in zip(axes, FEATURES):
        sns.histplot(df[f], bins=30, color=PURPLE, ax=ax)
        ax.set_title(f)
    for ax in axes[len(FEATURES):]:
        ax.axis("off")
    save_fig("eda_features.png")


def plot_corr(df):
    corr = df.corr()
    plt.figure(figsize=(7, 8))
    sns.heatmap(corr.loc[FEATURES, TARGETS], cmap="RdYlGn", center=0, annot=True,
                fmt=".2f", linewidths=0.4)
    plt.title("Correlation features vs cibles")
    save_fig("eda_corr_features_targets.png")

    size = max(8, 0.55 * len(corr))
    plt.figure(figsize=(size, size * 0.85))
    sns.heatmap(corr, cmap="RdYlGn", center=0, annot=len(corr) <= 20, fmt=".2f",
                linewidths=0.4, square=True)
    plt.title("Correlations Pearson")
    save_fig("eda_heatmap.png")


def top_features(df, target, k=6):
    return df[FEATURES].corrwith(df[target]).abs().sort_values(ascending=False).head(k).index.tolist()


def plot_scatter(df, target):
    top = top_features(df, target)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, col in zip(axes.flatten(), top):
        ax.scatter(df[col], df[target], s=10, alpha=0.5, color=PURPLE)
        ax.set_xlabel(col)
        ax.set_ylabel(target)
        ax.set_title(f"corr = {df[col].corr(df[target]):+.3f}")
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"Features les plus liees a {target}")
    save_fig(f"eda_scatter_{target}.png")


def plot_box(df, target):
    top = top_features(df, target)
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    for ax, col in zip(axes.flatten(), top):
        bins = pd.qcut(df[col], q=5, labels=False, duplicates="drop")
        #visualsition the influence of each groupes of featrues (small values to the bigs value group effects  for each features)
        sns.boxplot(x=bins, y=df[target], color=CYAN, showfliers=False, ax=ax)
        ax.set_xlabel(f"{col} (quintile)")
        ax.set_ylabel(target)
        ax.grid(True, alpha=0.3)
    fig.suptitle(f"{target} par quintile des features principales")
    save_fig(f"eda_box_{target}.png")


def main():
    df = load_data()
    summary(df)
    plot_targets(df)
    plot_features(df)
    plot_corr(df)
    for t in TARGETS:
        plot_scatter(df, t)
        plot_box(df, t)


if __name__ == "__main__":
    main()