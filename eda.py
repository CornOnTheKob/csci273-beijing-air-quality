"""Reproducible Spark EDA. Full-period quality audits; training-only distributions."""
import json
from pyspark.sql import Window, functions as F
from cleaning import FEATURE_COLUMNS, NUMERIC_COLUMNS, write_text
from daily_features import TRAIN_END


def write_eda(cleaned, daily, run):
    spark = cleaned.sparkSession
    def save(name, records):
        write_text(spark, run+"/reports/eda/"+name+".json", json.dumps(records, indent=2, default=str, allow_nan=False))
    def rows(df):
        return [r.asDict(recursive=True) for r in df.collect()]
    def missing_group(keys):
        return (cleaned.withColumn("event_month", F.date_format("event_date","yyyy-MM")).groupBy(*keys)
                .agg(F.count("*").alias("rows"), *[F.count(F.when(F.col(c).isNull(),1)).alias(c+"_missing") for c in FEATURE_COLUMNS])
                .orderBy(*keys))
    save("missing_by_station", rows(missing_group(["station"])))
    save("missing_by_station_month", rows(missing_group(["station","event_month"])))
    patterns = cleaned.withColumn("missing_columns", F.concat_ws(",", *[F.when(F.col(c).isNull(), F.lit(c)) for c in FEATURE_COLUMNS]))
    save("missing_patterns", rows(patterns.groupBy("missing_columns").count().orderBy(F.desc("count")).limit(30)))
    missing = (cleaned.select("station","event_ts", F.explode(F.array(*[
        F.struct(F.lit(c).alias("feature"), F.col(c).isNull().alias("missing")) for c in FEATURE_COLUMNS])).alias("cell"))
        .filter("cell.missing").select("station","event_ts", F.col("cell.feature").alias("feature")))
    w = Window.partitionBy("station","feature").orderBy("event_ts")
    # Cast the timezone-free timestamp to local timestamp before epoch arithmetic.
    missing = missing.withColumn("seconds", F.col("event_ts").cast("timestamp").cast("long"))
    missing = missing.withColumn("new_gap", F.when(F.col("seconds")-F.lag("seconds").over(w) == 3600, 0).otherwise(1))
    missing = missing.withColumn("gap", F.sum("new_gap").over(w.rowsBetween(Window.unboundedPreceding, Window.currentRow)))
    gaps = missing.groupBy("station","feature","gap").agg(F.count("*").alias("hours"), F.min("event_ts").alias("start"), F.max("event_ts").alias("end")).cache()
    summary = rows(gaps.groupBy("feature").agg(F.count("*").alias("gaps"), F.sum("hours").alias("missing_hours"),
        F.percentile_approx("hours", 0.5, 10000).alias("median_gap_hours"), F.max("hours").alias("longest_gap_hours")).orderBy("feature"))
    longest = rows(gaps.orderBy(F.desc("hours"),"station","feature","start").limit(30))
    save("missing_gap_summary", summary)
    save("longest_missing_gaps", longest)
    gaps.unpersist()
    train = cleaned.filter(F.col("event_date") <= TRAIN_END)
    stats = []
    for c in NUMERIC_COLUMNS.values():
        stats += [F.struct(F.count(c).alias("observed"), F.min(c).alias("min"), F.max(c).alias("max"),
                           F.avg(c).alias("mean"), F.stddev(c).alias("stddev"),
                           F.percentile_approx(c, [0.01,0.25,0.5,0.75,0.95,0.99], 10000).alias("quantiles")).alias(c)]
    save("training_numeric_summary", train.agg(*stats).first().asDict(recursive=True))
    save("training_monthly_means", rows(train.groupBy(F.date_format("event_date","yyyy-MM").alias("month")).agg(
        *[F.avg(c).alias(c) for c in NUMERIC_COLUMNS.values()]).orderBy("month")))
    correlations = train.agg(*[F.struct(F.corr("pm25",c).alias("correlation"),
        F.count(F.when(F.col("pm25").isNotNull() & F.col(c).isNotNull(),1)).alias("paired_observations")).alias(c)
        for c in NUMERIC_COLUMNS.values() if c != "pm25"]).first().asDict(recursive=True)
    save("training_pm25_correlations", correlations)
    coverage = rows(daily.groupBy("pm25_observed_count").count().orderBy("pm25_observed_count"))
    save("daily_pm25_coverage", coverage)
    anomalies = cleaned.agg(F.count(F.when(F.col("co") % 100 != 0, 1)).alias("co_not_multiple_of_100"),
                            F.count(F.when(F.col("co") == 10000, 1)).alias("co_at_10000"),
                            F.count(F.when(F.col("o3") == 1071, 1)).alias("o3_at_1071"),
                            F.count(F.when(F.col("pm25") == 999, 1)).alias("pm25_at_999")).first().asDict()
    save("suspicious_value_counts", anomalies)
    save("ozone_1071_occurrences", rows(cleaned.filter("o3 = 1071").select("station","event_ts","source_file","source_row_no").orderBy("station","event_ts")))
    return {"directory":"reports/eda", "distributions_period":"2013-03-01 through "+TRAIN_END,
            "quality_period":"full input period", "gap_summary":summary, "longest_gaps":longest[:3],
            "suspicious_value_counts":anomalies}
