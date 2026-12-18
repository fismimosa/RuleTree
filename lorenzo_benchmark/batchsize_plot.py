import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ===== SETTINGS =====
_path = "conclusi/sintetici/batch size variabile"
_name = "B_[2, 4, 8, 16, 32, 64, 128, 256]_benchmark_results_20260821-151659.csv"
FILE_PATH = f"{_path}/{_name}"

METRICS = ["fit_time", "peak_memory_mb", "f1_score"]
VERSIONS = ["Matrix AB", "Flat Matrix"]

FEATURES = [32, 512]   # numero di features da fissare
YLABEL=False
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
        grouped = df.groupby(["batch_size", "version"])[METRIC]

        mean = grouped.mean().reset_index()
        std = grouped.std().reset_index()


        stats = (
            df.groupby(["batch_size", "version"])[METRIC]
            .agg(["mean", "std"])
            .fillna(0)
            .reset_index()
        )

        # ===== PLOT =====
        plt.figure(figsize=(16, 12))


        for version in stats["version"].unique():
            m = (
                stats[stats["version"] == version]
                .sort_values("batch_size")
            )

            plt.plot(
                m["batch_size"],
                m["mean"],
                marker="o",
                label=version
            )

            plt.fill_between(
                m["batch_size"],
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

        # ===== X =====
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.xaxis.get_major_formatter().set_scientific(False)
        ax.xaxis.get_major_formatter().set_useOffset(False)
        ax.xaxis.set_minor_locator(ticker.NullLocator())

        # ===== Y =====
        # ===== Y =====
        if METRIC == "peak_memory_mb":
            subs = [1, 2, 5]
        else:
            subs = [1, 2, 3, 4, 5, 6, 7, 8, 9]

        ax.yaxis.set_major_locator(
            ticker.LogLocator(
                base=10,
                subs=subs
            )
        )

        ax.yaxis.set_major_formatter(
            ticker.FuncFormatter(lambda y, _: f"{y:g}")
        )

        ax.yaxis.set_minor_locator(ticker.NullLocator())

        if XLABEL:
            ax.set_xlabel("Batch size", fontsize=50)

        if YLABEL:
            ax.set_ylabel(METRIC, fontsize=50)

        if XTICKS:
            batches = sorted(df["batch_size"].unique())
            plt.xticks(
                batches
            )
        else:
            plt.xticks([])

        # Grid
        ax.grid(True, alpha=0.4)

        plt.legend(fontsize=50)
        plt.tight_layout()

        plt.savefig(
            f"{_path}/plot_features_{FEATURES_NUM}_{METRIC}_bsize_"
            f"{_name}.png"
        )

        plt.close()