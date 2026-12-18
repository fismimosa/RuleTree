import os
import time
import tracemalloc

import numpy as np
import pandas as pd
from fairlearn.metrics import demographic_parity_difference

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from RuleTree.stumps.classification.matrix.DecisionTreeStumpClassifierFlatMatrix import \
    DecisionTreeStumpClassifierFlatMatrix

from RuleTree.tree.RuleTreeClassifier import RuleTreeClassifier

from benchmark.evaluation_utils import evaluate_clf, evaluate_expl


# ==================================================
# SETTINGS
# ==================================================

DATASET_FOLDER = "../datasets/CLF"
OUTPUT_FOLDER = "real_benchmark_results"

MAX_ROWS = 50000
N_RUNS = 5

DEPTH = 8
BATCH_SIZE = 32
N_BINS = 128


# ==================================================
# MODELS
# ==================================================

models = [
    (
        "Decision Tree",
        lambda: DecisionTreeClassifier(
            max_depth=DEPTH,
            random_state=42
        )
    ),

    (
        "RuleTree",
        lambda: RuleTreeClassifier(
            max_depth=DEPTH,
            random_state=42
        )
    ),

    (
        "Flat Matrix",
        lambda: RuleTreeClassifier(
            max_depth=DEPTH,
            base_stumps=DecisionTreeStumpClassifierFlatMatrix(
                random_state=42,
                batch_size=BATCH_SIZE,
                n_bins=N_BINS
            ),
            random_state=42
        )
    )
]


# ==================================================
# CHECK FOLDERS
# ==================================================

if not os.path.exists(DATASET_FOLDER):
    print(f"Error: {DATASET_FOLDER} not found.")
    exit(1)

os.makedirs(OUTPUT_FOLDER, exist_ok=True)


# ==================================================
# GLOBAL RESULTS
# ==================================================

results = []
skipped = []


# ==================================================
# BENCHMARK
# ==================================================

for file in sorted(os.listdir(DATASET_FOLDER)):

    if not file.endswith(".csv"):
        continue

    print(f"\nProcessing dataset: {file}")

    try:

        # ==================================================
        # LOAD DATASET
        # ==================================================

        path = os.path.join(DATASET_FOLDER, file)

        df = pd.read_csv(path)

        if len(df) > MAX_ROWS:
            print(
                f"Skipping {file}: "
                f"too large ({len(df)} rows)"
            )

            skipped.append(file)
            continue

        X = df.iloc[:, :-1].copy()
        y = df.iloc[:, -1].values

        n_records = len(X)
        n_features_original = X.shape[1]

        if len(X) == 0:
            raise ValueError("Empty dataset")

        # ==================================================
        # TARGET ENCODING
        # ==================================================

        if y.dtype == object or isinstance(y[0], str):
            le = LabelEncoder()
            y = le.fit_transform(y)

        # ==================================================
        # TRAIN / TEST SPLIT
        # ==================================================

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.3,
            random_state=42
        )

        # ==================================================
        # CATEGORICAL FEATURES ENCODING
        # ==================================================

        categorical_mask = X_train.dtypes.isin(
            ["object", "category"]
        )

        categorical_indices = [
            i for i, is_cat in enumerate(categorical_mask)
            if is_cat
        ]

        if len(categorical_indices) > 0:
            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False
            )

            # Feature categoriche
            X_train_categorical = encoder.fit_transform(
                X_train.iloc[:, categorical_indices]
            )

            X_test_categorical = encoder.transform(
                X_test.iloc[:, categorical_indices]
            )

            # Feature numeriche
            numerical_indices = [
                i for i in range(X_train.shape[1])
                if i not in categorical_indices
            ]

            X_train_numerical = X_train.iloc[
                :, numerical_indices
            ].values

            X_test_numerical = X_test.iloc[
                :, numerical_indices
            ].values

            # Ricostruzione finale
            X_train = np.hstack([
                X_train_numerical,
                X_train_categorical
            ])

            X_test = np.hstack([
                X_test_numerical,
                X_test_categorical
            ])

        # ==================================================
        # DATASET DIMENSIONS
        # ==================================================

        n_features = X_train.shape[1]

        for run in range(1, N_RUNS + 1):

            for model_name, model_factory in models:

                print(
                    f"Run {run}/{N_RUNS} - "
                    f"{model_name}"
                )

                clf = model_factory()


                # ==================================================
                # FIT TIME + MEMORY
                # ==================================================

                tracemalloc.start()

                start_time = time.time()

                try:

                    clf.fit(
                        X_train,
                        y_train
                    )

                except Exception as e:

                    tracemalloc.stop()
                    raise e

                end_time = time.time()

                current, peak = tracemalloc.get_traced_memory()

                tracemalloc.stop()

                fit_time = end_time - start_time

                peak_memory_mb = (
                    peak / (1024 * 1024)
                )


                # ==================================================
                # PREDICTIONS
                # ==================================================

                y_pred = clf.predict(X_test)

                y_pred_proba = clf.predict_proba(X_test)


                # ==================================================
                # EVALUATION
                # ==================================================

                metrics = (
                    evaluate_clf(
                        y_test,
                        y_pred,
                        y_pred_proba
                    )
                    |
                    evaluate_expl(clf)
                )




                # ==================================================
                # RESULTS
                # ==================================================

                row = {
                    "run": run,
                    "version": model_name,
                    "dataset": file,
                    "depth": DEPTH,
                    # Parametri utilizzati solo da Flat Matrix
                    "batch_size": (
                        BATCH_SIZE
                        if model_name == "Flat Matrix"
                        else None
                    ),
                    "n_bins": (
                        N_BINS
                        if model_name == "Flat Matrix"
                        else None
                    ),
                    "fit_time": fit_time,
                    "peak_memory_mb": peak_memory_mb,
                    "n_records": n_records,
                    "n_features_original": n_features_original,
                    "n_features": n_features,                }

                row.update(metrics)

                results.append(row)


        print(
            f"Completed dataset: {file}"
        )


    # ==================================================
    # DATASET ERROR
    # ==================================================

    except Exception as e:

        print(
            f"Skipping dataset {file} due to error: "
            f"{type(e).__name__}: {e}"
        )

        skipped.append(file)


# ==================================================
# SAVE ALL RESULTS
# ==================================================

df_results = pd.DataFrame(results)

if not df_results.empty:

    file_name = (
        f"benchmark_depth_{DEPTH}_"
        f"batch_{BATCH_SIZE}_"
        f"bins_{N_BINS}_"
        f"ALL_DATASETS.csv"
    )

    output_path = os.path.join(
        OUTPUT_FOLDER,
        file_name
    )

    df_results.to_csv(
        output_path,
        index=False,
        float_format="%.5f"
    )

    print(
        "\n=========================================="
    )
    print(
        "===== ALL BENCHMARKS SAVED ====="
    )
    print(
        "=========================================="
    )

    print(
        f"File: {output_path}"
    )

    print(
        f"Datasets processed: "
        f"{df_results['dataset'].nunique()}"
    )

    print(
        f"Total results: "
        f"{len(df_results)}"
    )

else:

    print(
        "\nNo datasets processed successfully!"
    )


# ==================================================
# SUMMARY
# ==================================================

print(
    "\nSkipped datasets:"
)

print(skipped)