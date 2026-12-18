import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ===== SETTINGS =====
_path = "conclusi/sintetici/B20 2048 features"
_name = "B_20_benchmark_results_20260704-202247.csv"
FILE_PATH = f"{_path}/{_name}"

METRICS = ["f1_score", "fit_time", "peak_memory_mb"]
VERSIONS = ["Matrix AB", "Flat Matrix"]
YLABEL=True
XLABEL=True
XTICKS=True

FEATURES = [512]

# ===== LOAD =====
df_all = pd.read_csv(FILE_PATH)

for FEATURES_NUM in FEATURES:

    for METRIC in METRICS:

        # ===== FILTER =====
        # Tengo anche Base perché serve per il confronto
        df = df_all[
            (df_all["n_features"] == FEATURES_NUM)
        ].copy()

        # ===== STATS =====
        stats = (
            df.groupby(["depth", "version"])[METRIC]
            .agg(["mean", "std"])
        )

        base = stats.xs("Base", level="version")

        values = {}

        # ==================================================
        # FIT TIME / MEMORY -> SPEED-UP
        # ==================================================
        if METRIC=="fit_time":

            for version in VERSIONS:

                matrix = stats.xs(version, level="version")

                # Base / Matrix
                ratio =  base["mean"] / matrix["mean"]

                # Propagazione approssimata della std
                ratio_std = ratio * (
                    (base["std"] / base["mean"]) ** 2 +
                    (matrix["std"] / matrix["mean"]) ** 2
                ) ** 0.5

                values[version] = {
                    "mean": ratio,
                    "low": ratio - ratio_std,
                    "high": ratio + ratio_std
                }

            ylabel = "Speed-up"

        # ==================================================
        # F1 -> DIFFERENZA
        # ==================================================
        elif METRIC=="peak_memory_mb":

            for version in VERSIONS:

                matrix = stats.xs(version, level="version")

                # Matrix / Base
                ratio =  matrix["mean"] / base["mean"]

                # Propagazione approssimata della std
                ratio_std = ratio * (
                    (base["std"] / base["mean"]) ** 2 +
                    (matrix["std"] / matrix["mean"]) ** 2
                ) ** 0.5

                values[version] = {
                    "mean": ratio,
                    "low": ratio - ratio_std,
                    "high": ratio + ratio_std
                }

            ylabel = "Overhead"

        else:

            for version in VERSIONS:

                matrix = stats.xs(version, level="version")

                # Matrix - Base
                delta = matrix["mean"] - base["mean"]

                # Propagazione della std della differenza
                delta_std = abs(base["std"] - matrix["std"])

                values[version] = {
                    "mean": delta,
                    "low": delta - delta_std,
                    "high": delta + delta_std
                }

            ylabel = r"$\Delta$ F1-score"

        # ===== PLOT =====
        plt.figure(figsize=(16, 12))

        for version, value in values.items():

            plt.plot(
                value["mean"].index,
                value["mean"].values,
                marker="o",
                label=version
            )

            plt.fill_between(
                value["mean"].index,
                value["low"].values,
                value["high"].values,
                alpha=0.2
            )

        # ===== AXES =====
        ax = plt.gca()

        ax.set_title(f"{FEATURES_NUM} Features", fontsize=60)

        ax.tick_params(axis="both", which="major", labelsize=60)

        plt.xscale("log")
        ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.xaxis.get_major_formatter().set_scientific(False)
        ax.xaxis.get_major_formatter().set_useOffset(False)
        ax.xaxis.set_minor_locator(ticker.NullLocator())

        ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.yaxis.get_major_formatter().set_scientific(False)
        ax.yaxis.get_major_formatter().set_useOffset(False)
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

        if XLABEL:
            ax.set_xlabel("Depth", fontsize=60)

        if YLABEL:
            ax.set_ylabel(ylabel, fontsize=60)

        if METRIC == "f1_score":
            max_abs = max(
                max(abs(value["low"].min()), abs(value["high"].max()))
                for value in values.values()
            )

            ax.set_ylim(-max_abs, max_abs)


        # ===== X TICKS =====
        if XTICKS:

            depths = sorted(df["depth"].unique())
            plt.xticks(
                depths
            )
        else:
            plt.xticks([])

        # Grid
        ax.grid(True, alpha=0.4)

        plt.legend(fontsize=60)
        plt.tight_layout()

        # ===== SAVE =====
        plt.savefig(
            f"{_path}/"
            f"plot_features_{FEATURES_NUM}_"
            f"{METRIC}_speedup_"
            f"{_name}.png"
        )

        plt.close()