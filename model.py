"""Next-day high-PM2.5 classifier: same model, two imputers, chronological evaluation.

Order of operations (unit = one station-day):
  processed daily rows (labels + both imputations, from cleaning.py)
  -> keep label_status = 'eligible'
  -> choose model settings on validation (custom-imputer features)
  -> refit the chosen settings on train only, once per imputer
  -> score the test split once; compare against the training-majority baseline.

Every learned step (StringIndexer, OneHotEncoder, StandardScaler, classifier) is
fitted on training rows only. Features describe the feature day (event_date);
the label describes the next calendar day (target_date), so no feature is
measured on the day being predicted.
"""
from pyspark.ml import Pipeline
from pyspark.ml.classification import LogisticRegression, RandomForestClassifier
from pyspark.ml.feature import OneHotEncoder, StandardScaler, StringIndexer, VectorAssembler
from pyspark.sql import functions as F, types as T

from daily_features import NUMERIC_FEATURES

LABEL = "label"
CALENDAR_FEATURES = ["month_sin", "month_cos"]
# Columns that must never reach the feature vector (labels, future values, identifiers).
FORBIDDEN = {"label", "label_status", "target_date", "target_pm25_mean_observed",
             "target_pm25_observed_count", "split", "event_date", "source_file", "source_row_no"}
IMPUTERS = {"custom": "_filled", "baseline": "_baseline_filled"}

# Candidate settings, compared on the validation split only.
CANDIDATES = [
    {"name": "logreg_l2_0.0", "kind": "logreg", "regParam": 0.0},
    {"name": "logreg_l2_0.01", "kind": "logreg", "regParam": 0.01},
    {"name": "logreg_l2_0.1", "kind": "logreg", "regParam": 0.1},
    {"name": "rf_100_d5", "kind": "rf", "numTrees": 100, "maxDepth": 5},
    {"name": "rf_100_d8", "kind": "rf", "numTrees": 100, "maxDepth": 8},
]
SEED = 273
# P(class 1) from the probability vector; a tiny row-level UDF avoids a pandas dependency.
PROBABILITY_HIGH = F.udf(lambda v: float(v[1]) if v is not None else None, T.DoubleType())


def feature_columns(suffix):
    """Numeric inputs and categorical inputs for one imputation strategy."""
    numeric = [c + suffix for c in NUMERIC_FEATURES] + CALENDAR_FEATURES
    categorical = ["station", "wd_mode" + suffix]
    leaked = FORBIDDEN.intersection(numeric + categorical)
    if leaked:
        raise ValueError(f"Leakage: forbidden columns in features: {sorted(leaked)}")
    return numeric, categorical


def build_pipeline(suffix, candidate, tag):
    """tag keeps output column names unique so two fitted pipelines can score the same rows."""
    numeric, categorical = feature_columns(suffix)
    indexed = [f"{c}_idx_{tag}" for c in categorical]
    encoded = [f"{c}_ohe_{tag}" for c in categorical]
    stages = [StringIndexer(inputCols=categorical, outputCols=indexed, handleInvalid="keep",
                            stringOrderType="alphabetAsc"),
              OneHotEncoder(inputCols=indexed, outputCols=encoded, handleInvalid="keep"),
              VectorAssembler(inputCols=numeric, outputCol=f"num_{tag}", handleInvalid="error"),
              StandardScaler(inputCol=f"num_{tag}", outputCol=f"num_scaled_{tag}", withMean=True, withStd=True),
              VectorAssembler(inputCols=[f"num_scaled_{tag}"] + encoded, outputCol=f"features_{tag}")]
    outputs = dict(featuresCol=f"features_{tag}", labelCol=LABEL, predictionCol=f"prediction_{tag}",
                   probabilityCol=f"probability_{tag}", rawPredictionCol=f"raw_{tag}")
    if candidate["kind"] == "logreg":
        model = LogisticRegression(regParam=candidate["regParam"], elasticNetParam=0.0, maxIter=200, **outputs)
    else:
        model = RandomForestClassifier(numTrees=candidate["numTrees"], maxDepth=candidate["maxDepth"],
                                       seed=SEED, **outputs)
    return Pipeline(stages=stages + [model])


def classification_metrics(df, label_col, prediction_col):
    """Binary metrics from the 2x2 confusion counts (a tiny aggregate, safe to collect)."""
    counts = {(int(r[0]), int(r[1])): r[2] for r in
              df.groupBy(label_col, prediction_col).count().collect()}
    cm = {f"actual_{a}_predicted_{p}": counts.get((a, p), 0) for a in (0, 1) for p in (0, 1)}
    n = sum(cm.values())
    per_class, weighted_f1 = {}, 0.0
    for c in (0, 1):
        tp = counts.get((c, c), 0)
        predicted = sum(v for (a, p), v in counts.items() if p == c)
        support = sum(v for (a, p), v in counts.items() if a == c)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[str(c)] = {"precision": precision, "recall": recall, "f1": f1, "support": support}
        weighted_f1 += f1 * support
    return {"rows": n, "accuracy": (cm["actual_0_predicted_0"] + cm["actual_1_predicted_1"]) / n if n else None,
            "weighted_f1": weighted_f1 / n if n else None, "per_class": per_class, "confusion_matrix": cm}


def majority_class(train):
    row = train.groupBy(LABEL).count().orderBy(F.desc("count"), LABEL).first()
    return float(row[LABEL])


def run_models(processed):
    """Returns (test predictions DataFrame, metrics dict)."""
    eligible = processed.filter("label_status = 'eligible'")
    train = eligible.filter("split = 'train'").cache()
    validation = eligible.filter("split = 'validation'").cache()
    test = eligible.filter("split = 'test'").cache()
    try:
        for name, part in [("train", train), ("validation", validation), ("test", test)]:
            if part.select(LABEL).distinct().count() < 2:
                raise ValueError(f"{name} split needs both classes")

        # 1) Model selection: validation split, custom-imputer features.
        selection = []
        for cand in CANDIDATES:
            fitted = build_pipeline(IMPUTERS["custom"], cand, "sel").fit(train)
            scored = fitted.transform(validation)
            selection.append({"candidate": cand["name"], "settings": cand,
                              "validation": classification_metrics(scored, LABEL, "prediction_sel")})
        best = max(selection, key=lambda s: (s["validation"]["weighted_f1"], -CANDIDATES.index(s["settings"])))
        chosen = best["settings"]

        # 2) Same chosen settings, refit on train once per imputer; score test once.
        scored = test
        results = {}
        for name, suffix in IMPUTERS.items():
            fitted = build_pipeline(suffix, chosen, name).fit(train)
            scored = fitted.transform(scored)
            results[name] = {"features": dict(zip(["numeric", "categorical"], feature_columns(suffix))),
                             "validation": classification_metrics(fitted.transform(validation), LABEL, f"prediction_{name}"),
                             "test": None}
        scored = scored.cache()
        for name in IMPUTERS:
            results[name]["test"] = classification_metrics(scored, LABEL, f"prediction_{name}")

        # 3) Predictive baseline: always the training majority class.
        majority = majority_class(train)
        scored = scored.withColumn("prediction_majority", F.lit(majority))
        majority_metrics = classification_metrics(scored, LABEL, "prediction_majority")

        imputed_cols = [c + "_filled_was_imputed" for c in NUMERIC_FEATURES + ["wd_mode"]]
        predictions = scored.select(
            "station", "event_date", "target_date", "split", "label", "target_pm25_mean_observed",
            *[F.col(f"prediction_{n}") for n in IMPUTERS],
            *[PROBABILITY_HIGH(f"probability_{n}").alias(f"probability_high_{n}") for n in IMPUTERS],
            "prediction_majority",
            sum(F.col(c).cast("int") for c in imputed_cols).alias("features_imputed_custom"))
        metrics = {
            "task": "binary classification: next calendar day mean PM2.5 > threshold at the same station",
            "unit": "station-day; features from event_date, label from target_date = event_date + 1",
            "prediction_time": "after the last hourly reading (hour 23) of event_date",
            "rows": {"train": train.count(), "validation": validation.count(), "test": test.count()},
            "class_counts": {s: {str(int(r[LABEL])): r["count"] for r in part.groupBy(LABEL).count().collect()}
                             for s, part in [("train", train), ("validation", validation), ("test", test)]},
            "model_selection": {"metric": "validation weighted F1 (custom-imputer features)",
                                "candidates": selection, "chosen": chosen},
            "imputer_comparison": results,
            "majority_baseline": {"predicted_class": majority, "test": majority_metrics},
            "notes": ["Test split scored once, after settings were fixed on validation.",
                      "Custom and baseline differ only in the imputed feature columns."]}
        return predictions, metrics
    finally:
        train.unpersist()
        validation.unpersist()
        test.unpersist()
