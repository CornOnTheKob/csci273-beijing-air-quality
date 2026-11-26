"""Run python view_results.py to inspect the latest completed local run."""
import json
from pathlib import Path
from cleaning import build_spark


def main():
    runs = Path(__file__).resolve().parent / "out/runs"
    reports = [p for p in runs.glob("*/reports/data_quality.json")
               if (p.parent.parent / "RUN_COMPLETE.json").exists()
               and json.loads(p.read_text()).get("versions", {}).get("spark") == "3.5.2"]
    if not reports:
        print("No completed Spark 3.5.2 run found. Run python cleaning.py first.")
        return
    path = max(reports, key=lambda p: p.stat().st_mtime)
    report = json.loads(path.read_text())
    run = path.parent.parent
    print(f"\nResults folder: {run}")
    print(f"Hourly records: {report['counts']['valid']:,}")
    print(f"Rejected records: {report['counts']['rejected']:,}")
    print(f"Daily records: {report['daily']['station_days']:,}")
    print("\nMissing hourly measurements:")
    for name, stats in report['missing_before_imputation'].items():
        print(f"  {name:6} {stats['missing']:>7,}  ({stats['rate']:.2%})")
    spark = build_spark()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        print("\nCleaned hourly data (first 10 rows):")
        hourly = spark.read.parquet(str(run / "cleaned"))
        hourly.select("station", "event_ts", "pm25", "pm10", "temp", "rain").orderBy("station", "event_ts").show(10, truncate=False)
        print("Daily summaries (first 10 rows):")
        daily = spark.read.parquet(str(run / "aggregates"))
        daily.select("station", "event_date", "pm25_mean_observed", "pm25_observed_count", "pm25_coverage").orderBy("station", "event_date").show(10, truncate=False)
        print("Example days where the CO feature was filled:")
        processed = spark.read.parquet(str(run / "processed"))
        processed.filter("co_mean is null").select("station", "event_date", "co_mean", "co_mean_filled", "co_mean_filled_source", "split").orderBy("station", "event_date").show(10, truncate=False)

        # > Ground truth: tomorrow's observed mean PM2.5 at the same station
        # >> label = 1 when it is above the threshold; null when no fair answer exists
        print("Next-day labels (ground truth), first 10 rows:")
        processed.select("station", "event_date", "split", "pm25_mean", "target_date",
                         "target_pm25_mean_observed", "target_pm25_observed_count",
                         "label_status", "label").orderBy("station", "event_date").show(10, truncate=False)
        print("Label status by split (only 'eligible' rows are used for training and testing):")
        processed.groupBy("split", "label_status").count().orderBy("split", "label_status").show(truncate=False)
        print("Class counts on eligible rows (label 1 = next day above the threshold):")
        processed.filter("label_status = 'eligible'").groupBy("split", "label").count().orderBy("split", "label").show(truncate=False)
        print(f"Full quality report: {path}")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
