import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

# ===== SETTINGS =====
_path = "conclusi/sintetici/scikit"
_name= "benchmark_results_20260924-103915.csv"
FILE_PATH = f"{_path}/{_name}"
METRICS = ["fit_time", "peak_memory_mb", "f1_score"]
VERSIONS = ["Flat Matrix", "Sci-Kit Learn"] # ["Base", "MatrixAB", "MatrixV2"]
DEPTHS=[4]
BATCH_SIZES=[32]
BINS=[2]
N_RECORDS=[100000]

# ===== LOAD =====
df_all = pd.read_csv(FILE_PATH)

for DEPTH in DEPTHS:
    for BATCH_SIZE in BATCH_SIZES:
        for BIN in BINS:
            for N_RECORD in N_RECORDS:
                for METRIC in METRICS:
                    # Filtra solo la profondità desiderata
                    # Filtra le versioni
                    df = df_all[
                        (df_all["depth"] == DEPTH) &
                        (df_all["batch_size"] == BATCH_SIZE) &
                        (df_all["n_bins"] == BIN) &
                        (df_all["version"].isin(VERSIONS))
                        ].copy()

                    # ===== GROUP =====
                    grouped = df.groupby(["n_features", "version"])[METRIC]

                    mean = grouped.mean().reset_index()
                    std = grouped.std().reset_index()

                    # ===== PLOT =====
                    plt.figure(figsize=(10, 7))

                    stats = (
                        df.groupby(["n_features", "version"])[METRIC]
                        .agg(["mean", "std"])
                        .fillna(0)
                        .reset_index()
                    )

                    for version in stats["version"].unique():
                        m = (
                            stats[stats["version"] == version]
                            .sort_values("n_features")
                        )

                        plt.plot(
                            m["n_features"],
                            m["mean"],
                            marker="o",
                            label=version
                        )

                        plt.fill_between(
                            m["n_features"],
                            (m["mean"] - m["std"]),
                            (m["mean"] + m["std"]),
                            alpha=0.2
                        )
                    # ===== FORMAT =====
                    ax = plt.gca()
                    ax.tick_params(axis="both", which="both", labelsize=20)

                    ax.set_xlabel("Number of Features", fontsize=20)
                    ax.set_ylabel(METRIC + " (sec)" if METRIC == 'fit_time' else METRIC, fontsize=20)



                    plt.xscale("log")

                    features = sorted(df["n_features"].unique())
                    plt.xticks(
                        features,
                        rotation=45,
                        ha="right",
                        fontsize=20
                    )

                    ax = plt.gca()

                    # ===== X AXIS =====
                    ax.xaxis.set_major_formatter(ticker.ScalarFormatter())
                    ax.xaxis.get_major_formatter().set_scientific(False)
                    ax.xaxis.get_major_formatter().set_useOffset(False)

                    # ===== Y AXIS =====
                    if METRIC == "f1_score":
                        # F1 score: scala lineare, più leggibile
                        ax.set_yscale("linear")
                        ax.yaxis.set_major_locator(ticker.MultipleLocator(0.05))
                        ax.yaxis.set_major_formatter(ticker.FormatStrFormatter("%.2f"))
                    else:
                        ax.set_yscale("log")

                        # Major ticks: 1, 10, 100, 1000, ...
                        ax.yaxis.set_major_locator(
                            ticker.LogLocator(base=10, subs=(1.0,))
                        )

                        # Minor ticks: 2, 4, 6, 8 × 10^n
                        ax.yaxis.set_minor_locator(
                            ticker.LogLocator(base=10, subs=(2, 5))
                        )

                        # Etichette dei major tick
                        ax.yaxis.set_major_formatter(
                            ticker.FuncFormatter(lambda x, pos: f"{x:g}")
                        )

                        ax.yaxis.set_minor_formatter(
                            ticker.FuncFormatter(lambda x, pos: f"{x:g}")
                        )

                    # ===== GRID =====
                    ax.grid(True, alpha=0.4)

                    plt.legend(fontsize=20)
                    plt.tight_layout()

                    #plt.gca().yaxis.set_major_locator(ticker.MaxNLocator(20))

                    plt.savefig(
                        f"{_path}/plot_{DEPTH}_{N_RECORD}_{METRIC}_b_{BATCH_SIZE}_bin_{BIN}_"
                        f"{FILE_PATH.split('/')[-1]}.png"
                    )
                    plt.close()