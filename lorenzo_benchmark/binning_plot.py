import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ===== SETTINGS =====
_path = "conclusi/sintetici/BINNING B20 2048 features"
_name = "BIN_B_[20]_benchmark_results_20260813-100920.csv"
FILE_PATH = f"{_path}/{_name}"

METRICS = ["f1_score"]
VERSIONS = ["Matrix AB", "Flat Matrix"]

FEATURES = [32]   # numero di features da fissare
YLABEL=True
XLABEL=True
XTICKS=True

# ===== LOAD =====
df_all = pd.read_csv(FILE_PATH)


for FEATURES_NUM in FEATURES:
    for METRIC in METRICS:

        # Fisso il numero di features e filtro le versioni
        df = df_all[
            (df_all["n_features"] == FEATURES_NUM) &
            (df_all["version"].isin(VERSIONS))
        ].copy()

        # ===== GROUP =====
        grouped = df.groupby(["n_bins", "version"])[METRIC]

        mean = grouped.mean().reset_index()
        std = grouped.std().reset_index()

        stats = (
            df.groupby(["n_bins", "version"])[METRIC]
            .agg(["mean", "std"])
            .fillna(0)
            .reset_index()
        )


        # ===== PLOT =====
        plt.figure(figsize=(16, 12))

        for version in stats["version"].unique():

            m = (
                stats[stats["version"] == version]
                .sort_values("n_bins")
            )

            plt.plot(
                m["n_bins"],
                m["mean"],
                marker="o",
                label=version
            )

            plt.fill_between(
                m["n_bins"],
                (m["mean"] - m["std"]),
                (m["mean"] + m["std"]),
                alpha=0.2
            )

        # ===== FORMAT =====
        ax = plt.gca()

        ax.set_title(f"{FEATURES_NUM} Features", fontsize=50)

        ax.tick_params(axis="x", which="major", labelsize=30)
        ax.tick_params(axis="y", which="major", labelsize=50)

        plt.xscale("log")
        plt.yscale("log")
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.xaxis.get_major_formatter().set_scientific(False)
        ax.xaxis.get_major_formatter().set_useOffset(False)
        ax.xaxis.set_minor_locator(ticker.NullLocator())

        ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.yaxis.get_major_formatter().set_scientific(False)
        ax.yaxis.get_major_formatter().set_useOffset(False)
        ax.yaxis.set_minor_locator(ticker.LogLocator())

        if XLABEL:
            ax.set_xlabel("Number of bins", fontsize=50)

        if YLABEL:
            ax.set_ylabel(METRIC, fontsize=50)


        if XTICKS:
            binnings = sorted(df["n_bins"].unique())
            plt.xticks(
                binnings
            )
        else:
            plt.xticks([])

        # Grid
        ax.grid(True, alpha=0.4)

        plt.legend(fontsize=50)
        plt.tight_layout()

        plt.savefig(
            f"{_path}/plot_features_{FEATURES_NUM}_{METRIC}_bins_"
            f"{_name}.png"
        )

        plt.close()