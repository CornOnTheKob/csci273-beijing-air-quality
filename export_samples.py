"""Export small CSV samples and the run reports for the submission (evidence only).

    python export_samples.py --run s3a://DESTINATION_BUCKET/runs/RUN_ID --out evidence/RUN_ID

Reads the saved outputs back from the run folder (S3 or local) with Spark and writes a
few hundred rows of each table locally, so results stay reviewable after cleanup.
The pipeline itself never writes results locally; this runs after the S3 run is complete.
"""
import argparse
import json
from pathlib import Path

from cleaning import build_spark

SAMPLES = {
    "aggregates": (["station", "event_date", "row_count", "pm25_observed_count", "pm25_mean_observed",
                    "pm25_max_observed", "temp_mean_observed", "wspm_max_observed"], 200),
    "processed": (["station", "event_date", "split", "label_status", "label", "co_mean", "co_mean_filled",
                   "co_mean_filled_source", "co_mean_baseline_filled"], 200),
    "predictions": (["station", "event_date", "target_date", "split", "label", "target_pm25_mean_observed",
                     "prediction_custom", "probability_high_custom", "prediction_baseline",
                     "probability_high_baseline", "prediction_majority", "features_imputed_custom"], 300),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", required=True, help="Run folder, e.g. s3a://bucket/runs/run-id")
    parser.add_argument("--out", required=True, help="Local folder for the CSV samples and report copies")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    spark = build_spark(s3=args.run.startswith("s3a://"))
    spark.sparkContext.setLogLevel("ERROR")
    try:
        spark.conf.set("spark.sql.sources.partitionColumnTypeInference.enabled", "false")
        for table, (columns, limit) in SAMPLES.items():
            df = spark.read.parquet(f"{args.run}/{table}").select(*columns).orderBy("station", "event_date").limit(limit)
            rows = df.collect()   # bounded by limit
            with (out / f"{table}_sample.csv").open("w") as f:
                f.write(",".join(columns) + "\n")
                for r in rows:
                    f.write(",".join("" if v is None else str(v) for v in r) + "\n")
            print(f"{table}: {len(rows)} sample rows")
        for name in ["reports/metrics.json", "reports/data_quality.json", "reports/aggregation_plan.txt", "RUN_COMPLETE.json"]:
            text = "\n".join(r.value for r in spark.read.text(f"{args.run}/{name}", wholetext=True).collect())
            (out / Path(name).name).write_text(text)
        print(json.dumps({"run": args.run, "exported_to": str(out)}))
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
