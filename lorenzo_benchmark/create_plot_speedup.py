import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ===== SETTINGS =====
_path = "conclusi/sintetici/2048 features regressore"
_name = "B_[20]_reg_benchmark_results_20260821-120021.csv"
FILE_PATH = f"{_path}/{_name}"

METRICS = ["r2", "fit_time", "peak_memory_mb"]
VERSIONS = ["Matrix AB", "Flat Matrix"]
X_AXIS = "n_features"
X_LABEL = "Number of Features"
DEPTHS = [2]

YLABEL = True

# do not touch
FAIRNESS_MEASURES = ["demographic_parity_difference", "demographic_parity_ratio", "equal_opportunity_difference", "equal_opportunity_ratio", "equalized_odds_difference", "equalized_odds_difference"]

# ===== LOAD =====
df_all = pd.read_csv(FILE_PATH)

for DEPTH in DEPTHS:
    for METRIC in METRICS:

        df = df_all[df_all["depth"] == DEPTH]

        # ===== MEDIE =====
        stats = (
            df.groupby([X_AXIS, "version"])[METRIC]
            .agg(["mean", "std"])
        )

        # ===== CALCOLO =====
        if METRIC == "fit_time":

            base = stats.xs("Base", level="version")
            values = {}

            for version in VERSIONS:
                matrix = stats.xs(version, level="version")

                # Base / Matrix
                ratio = base["mean"] / matrix["mean"]

                # Propagazione approssimata dell'errore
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

        elif METRIC == "peak_memory_mb":

            base = stats.xs("Base", level="version")
            values = {}

            for version in VERSIONS:
                matrix = stats.xs(version, level="version")

                # Matrix / Base
                ratio = matrix["mean"] / base["mean"]

                # Propagazione approssimata dell'errore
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

        elif METRIC=="f1_score" or METRIC=="r2":

            base = stats.xs("Base", level="version")
            values = {}

            for version in VERSIONS:
                matrix = stats.xs(version, level="version")

                delta = matrix["mean"] - base["mean"]

                # Propagazione approssimata
                delta_std = abs(base["std"] - matrix["std"])

                values[version] = {
                    "mean": delta,
                    "low": delta - delta_std,
                    "high": delta + delta_std
                }

            ylabel = r"$\Delta$ R2"

        else:
            values = {}

            for version in VERSIONS:
                matrix = stats.xs(version, level="version")

                values[version] = {
                    "mean": matrix["mean"],
                    "low": matrix["mean"] - matrix["std"],
                    "high": matrix["mean"] + matrix["std"]
                }

            ylabel = METRIC


        # ===== PLOT =====
        plt.figure(figsize=(20, 15))


        # Valori X trattati come categorie:
        # 0, .1, .3, .5, .7, 1, 1.5, ...
        features = sorted(df[X_AXIS].unique())
        x_pos = list(range(len(features)))

        for version, value in values.items():

            y = value["mean"].values
            low = value["low"].values
            high = value["high"].values

            plt.plot(
                x_pos,
                y,
                marker="o",
                label=version
            )

            plt.fill_between(
                x_pos,
                low,
                high,
                alpha=0.2
            )

        # ===== AXES =====
        ax = plt.gca()

        ax.tick_params(
            axis="both",
            which="major",
            labelsize=50
        )

        ax.tick_params(
            axis="x",
            which="major",
            labelsize=40
        )

        # X labels
        ax.set_xticks(x_pos)
        ax.set_xticklabels(
            [f"{x:g}".replace("0.", ".") for x in features]
        )

        # Y axis
        ax.yaxis.set_major_formatter(ticker.ScalarFormatter())
        ax.yaxis.get_major_formatter().set_scientific(False)
        ax.yaxis.get_major_formatter().set_useOffset(False)
        ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())

        ax.set_xlabel(
            X_LABEL,
            fontsize=50
        )

        if YLABEL and METRIC in FAIRNESS_MEASURES:
            ax.set_ylabel(
                ylabel,
                fontsize=40
            )

        if YLABEL and METRIC not in FAIRNESS_MEASURES:
            ax.set_ylabel(
                ylabel,
                fontsize=50
            )

        # ===== F1: asse Y centrato su 0 =====
        if METRIC == "f1_score" or METRIC=="r2":
            max_abs = max(
                max(
                    abs(value["low"].min()),
                    abs(value["high"].max())
                )
                for value in values.values()
            )

            ax.set_ylim(
                -max_abs,
                max_abs
            )

        # ===== GRID =====
        ax.grid(
            True,
            alpha=0.4
        )

        plt.legend(
            fontsize=60
        )

        plt.tight_layout()

        plt.savefig(
            f"{_path}/plot_{DEPTH}_{METRIC}_{_name}.png"
        )

        plt.close()