import datetime as dt
import math
import random

import pytest

from cleaning import s3a_options
from daily_features import NUMERIC_FEATURES
from model import FORBIDDEN, IMPUTERS, classification_metrics, feature_columns, run_models


def test_metrics_match_hand_calculation(spark):
    # 3 TN, 1 FP, 2 FN, 4 TP
    pairs = [(0.0, 0.0)]*3 + [(0.0, 1.0)] + [(1.0, 0.0)]*2 + [(1.0, 1.0)]*4
    m = classification_metrics(spark.createDataFrame(pairs, "label double, prediction double"), "label", "prediction")
    assert m["confusion_matrix"] == {"actual_0_predicted_0": 3, "actual_0_predicted_1": 1,
                                     "actual_1_predicted_0": 2, "actual_1_predicted_1": 4}
    assert m["accuracy"] == 0.7
    p1, r1 = 4/5, 4/6
    p0, r0 = 3/5, 3/4
    f1 = lambda p, r: 2*p*r/(p+r)
    assert math.isclose(m["per_class"]["1"]["precision"], p1) and math.isclose(m["per_class"]["1"]["recall"], r1)
    assert math.isclose(m["weighted_f1"], (4*f1(p0, r0) + 6*f1(p1, r1)) / 10)


def test_majority_style_constant_prediction_has_zero_minority_recall(spark):
    pairs = [(0.0, 0.0)]*6 + [(1.0, 0.0)]*4
    m = classification_metrics(spark.createDataFrame(pairs, "label double, prediction double"), "label", "prediction")
    assert m["accuracy"] == 0.6
    assert m["per_class"]["1"] == {"precision": 0.0, "recall": 0.0, "f1": 0.0, "support": 4}


def test_features_exclude_labels_targets_and_identifiers():
    for suffix in IMPUTERS.values():
        numeric, categorical = feature_columns(suffix)
        cols = numeric + categorical
        assert not FORBIDDEN.intersection(cols)
        assert not any(c.startswith("target_") or c == "label" for c in cols)
    # each strategy uses only its own filled columns
    custom = sum(feature_columns(IMPUTERS["custom"]), [])
    baseline = sum(feature_columns(IMPUTERS["baseline"]), [])
    assert not any("_baseline_" in c for c in custom)
    assert all(c.endswith("_baseline_filled") for c in baseline if c.endswith("_filled"))
    assert len([c for c in baseline if c.endswith("_baseline_filled")]) == len(NUMERIC_FEATURES) + 1


def synthetic_processed(spark, seed=7):
    """Daily rows shaped like cleaning.py's processed table; label depends on pm25."""
    rnd = random.Random(seed)
    rows, start = [], dt.date(2015, 1, 1)
    for i in range(240):
        split = "train" if i < 140 else "validation" if i < 190 else "test"
        station = ["A", "B"][i % 2] if split != "test" or i % 3 else "UNSEEN"  # unseen station only in test
        pm25 = rnd.uniform(10, 150)
        row = {"station": station, "event_date": start + dt.timedelta(days=i), "split": split,
               "target_date": start + dt.timedelta(days=i+1), "label_status": "eligible",
               "label": float(pm25 + rnd.gauss(0, 15) > 75), "target_pm25_mean_observed": pm25,
               "month_sin": 0.5, "month_cos": 0.5}
        for c in NUMERIC_FEATURES:
            v = pm25 if c.startswith("pm25") else rnd.uniform(0, 10)
            row[c+"_filled"], row[c+"_baseline_filled"], row[c+"_filled_was_imputed"] = v, v, False
        row["wd_mode_filled"] = row["wd_mode_baseline_filled"] = rnd.choice(["N", "S"])
        row["wd_mode_filled_was_imputed"] = False
        rows.append(row)
    rows.append({**rows[0], "label_status": "insufficient_target_coverage", "label": None})
    return spark.createDataFrame(rows)


def test_run_models_scores_only_eligible_test_rows(spark):
    processed = synthetic_processed(spark)
    predictions, metrics = run_models(processed)
    assert predictions.count() == 50 == metrics["rows"]["test"]
    assert {r.split for r in predictions.select("split").distinct().collect()} == {"test"}
    assert metrics["rows"] == {"train": 140, "validation": 50, "test": 50}
    assert metrics["model_selection"]["chosen"] in [c["settings"] for c in metrics["model_selection"]["candidates"]]
    for name in IMPUTERS:
        assert 0 <= metrics["imputer_comparison"][name]["test"]["accuracy"] <= 1
        assert predictions.filter(f"prediction_{name} is null or probability_high_{name} is null").count() == 0
    # a strong signal must beat the constant baseline
    assert metrics["imputer_comparison"]["custom"]["test"]["accuracy"] > metrics["majority_baseline"]["test"]["accuracy"]


def test_s3a_options_use_default_chain_and_optional_endpoint():
    real = s3a_options({"AWS_REGION": "ap-northeast-1"})
    assert real["spark.jars.packages"] == "org.apache.hadoop:hadoop-aws:3.3.4"
    assert "fs.s3a.endpoint" not in " ".join(real) or "endpoint.region" in " ".join(real)
    assert not any("secret" in k.lower() or "access.key" in k.lower() for k in real)
    emu = s3a_options({"AWS_ENDPOINT_URL": "https://127.0.0.1:9297"})
    assert emu["spark.hadoop.fs.s3a.path.style.access"] == "true"
    assert emu["spark.hadoop.fs.s3a.connection.ssl.enabled"] == "true"
