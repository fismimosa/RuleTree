import time
import pandas as pd
import tracemalloc
import datetime

from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from RuleTree.tree.RuleTreeClassifier import RuleTreeClassifier

from RuleTree.stumps.classification.DecisionTreeStumpClassifierBase import \
    DecisionTreeStumpClassifierBase

from RuleTree.stumps.classification.matrix.DecisionTreeStumpClassifierMatrixAB import \
    DecisionTreeStumpClassifierMatrixAB

from RuleTree.stumps.classification.matrix.DecisionTreeStumpClassifierFlatMatrix import \
    DecisionTreeStumpClassifierFlatMatrix

from benchmark.evaluation_utils import evaluate_clf, evaluate_expl


# ============================================================
# SETTINGS
# ============================================================

NUM_RECORDS = 100000

NUM_FEATURES = [
    2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048
]

INFORMATIVE_PERC = 0.8
REDUNDANT_PERC = 0.05
REPEATED_PERC = 0.05

N_RUNS = 5

BATCH_SIZE = [
    32
]

N_BINS = [2]          # [0] = nessun binning
MAX_DEPTH = [4,6]


# ============================================================
# FILE NAME
# ============================================================

FILE_NAME = (
    "benchmark_results_"
    + datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    + ".csv"
)

if BATCH_SIZE[0] != 0:
    FILE_NAME = "B_" + str(BATCH_SIZE) + "_" + FILE_NAME

if N_BINS[0] != 0:
    FILE_NAME = "BIN_" + FILE_NAME


# ============================================================
# RESULTS
# ============================================================

results = []


# ============================================================
# BENCHMARK
# ============================================================

try:

    for depth in MAX_DEPTH:

        for n_features in NUM_FEATURES:

            for n_bins in N_BINS:

                for batch_size in BATCH_SIZE:

                    print(
                        f"\n--- Dataset with {n_features} features, "
                        f"max_depth={depth}, "
                        f"n_bins={n_bins}, "
                        f"batch_size={batch_size} ---"
                    )

                    # ------------------------------------------------
                    # RUN LOOP
                    # ------------------------------------------------

                    for run in range(1, N_RUNS + 1):

                        print(f"\nRun {run}/{N_RUNS}")

                        # ====================================================
                        # DATASET
                        # ====================================================

                        X, y = make_classification(
                            n_samples=NUM_RECORDS,
                            n_features=n_features,
                            n_informative=round(
                                INFORMATIVE_PERC * n_features
                            ),
                            n_redundant=round(
                                REDUNDANT_PERC * n_features
                            ),
                            n_repeated=round(
                                REPEATED_PERC * n_features
                            ),
                            n_classes=2,
                            random_state=run
                        )

                        X_train, X_test, y_train, y_test = train_test_split(
                            X,
                            y,
                            test_size=0.3,
                            random_state=42
                        )

                        # ====================================================
                        # MODELS
                        # ====================================================

                        models = [
                            #(
                             #   "Base",
                              #  DecisionTreeStumpClassifierBase(
                               #     random_state=run
                               # )
                            #),
                            #(
                            #    "Matrix AB",
                            #    DecisionTreeStumpClassifierMatrixAB(
                            #        random_state=run,
                            #        batch_size=batch_size,
                            #        n_bins=(
                            #            n_bins
                            #            if n_bins != 0
                            #            else None
                            #        )
                            #    )
                            #),
                            (
                                "Sci-Kit Learn",
                                DecisionTreeClassifier(max_depth=depth, random_state=42)
                            ),
                            (
                                "Flat Matrix",
                                DecisionTreeStumpClassifierFlatMatrix(
                                    random_state=run,
                                    batch_size=batch_size,
                                    n_bins=(
                                        n_bins
                                        if n_bins != 0
                                        else None
                                    )
                                )
                            )
                        ]

                        # ====================================================
                        # MODEL LOOP
                        # ====================================================

                        for version_name, stump in models:

                            print(
                                f"  {version_name}"
                            )

                            clf = None

                            if version_name == "Sci-Kit Learn":
                                clf = stump
                            else:
                                clf = RuleTreeClassifier(
                                    max_depth=depth,
                                    base_stumps=stump,
                                    random_state=run
                                )

                            # ====================================================
                            # FIT: TIME + MEMORY
                            # ====================================================

                            tracemalloc.start()

                            start_time = time.time()

                            try:
                                clf.fit(X_train, y_train)
                            except Exception as e:
                                tracemalloc.stop()
                                raise e

                            end_time = time.time()

                            current, peak = (
                                tracemalloc.get_traced_memory()
                            )

                            tracemalloc.stop()

                            fit_time = end_time - start_time

                            peak_memory_mb = (
                                peak / (1024 * 1024)
                            )

                            # ====================================================
                            # PREDICTION
                            # ====================================================

                            y_pred = clf.predict(X_test)

                            y_pred_proba = clf.predict_proba(X_test)

                            # ====================================================
                            # METRICS
                            # ====================================================

                            metrics = (
                                evaluate_clf(
                                    y_test,
                                    y_pred,
                                    y_pred_proba
                                )
                                |
                                evaluate_expl(clf)
                            )

                            # ====================================================
                            # SAVE RESULT
                            # ====================================================

                            row = {
                                "n_features": n_features,
                                "depth": depth,
                                "batch_size": batch_size,
                                "n_bins": n_bins,
                                "n_records": NUM_RECORDS,
                                "run": run,
                                "version": version_name,
                                "fit_time": fit_time,
                                "peak_memory_mb": peak_memory_mb
                            }

                            row.update(metrics)

                            results.append(row)


except KeyboardInterrupt:

    print("\nBenchmark interrotto dall'utente.")

except Exception as e:

    print(f"\nErrore durante il benchmark: {e}")

finally:

    # ============================================================
    # SAVE CSV
    # ============================================================

    if results:

        df_results = pd.DataFrame(results)

        df_results.to_csv(
            "synth_benchmark_results/" + FILE_NAME,
            index=False,
            float_format="%.5f"
        )

        print(
            "\n===== BENCHMARK SAVED TO "
            + FILE_NAME
            + " ====="
        )

    else:

        print("\nNessun risultato da salvare.")