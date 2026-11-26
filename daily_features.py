"""Observed station-day summaries, coverage-qualified features and future labels."""
from pyspark.sql import Window, functions as F
from cleaning import NUMERIC_COLUMNS

TRAIN_END = "2015-07-25"
VALIDATION_END = "2016-05-12"
NUMERIC_FEATURES = [c+"_mean" for c in NUMERIC_COLUMNS.values() if c != "rain"] + ["rain_total"]


def split_for_date(column):
    return (F.when(column <= F.lit(TRAIN_END).cast("date"), "train")
            .when(column <= F.lit(VALIDATION_END).cast("date"), "validation").otherwise("test"))


def build_daily(cleaned, min_hours=18):
    if not 1 <= min_hours <= 24:
        raise ValueError("min_hours must be between 1 and 24")
    stats = [F.count("*").alias("row_count")]
    for c in NUMERIC_COLUMNS.values():
        stats += [F.count(c).alias(c+"_observed_count"), F.avg(c).alias(c+"_mean_observed"), F.max(c).alias(c+"_max_observed")]
    stats += [F.sum("rain").alias("rain_sum_observed"), F.count("wd").alias("wd_observed_count")]
    daily = cleaned.groupBy("station", "event_date").agg(*stats)
    for c in NUMERIC_COLUMNS.values():
        daily = daily.withColumn(c+"_coverage", F.col(c+"_observed_count") / F.lit(24.0))
        if c != "rain":
            daily = daily.withColumn(c+"_mean", F.when(F.col(c+"_observed_count") >= min_hours, F.col(c+"_mean_observed")))
    # A partial observed sum is not a full-day rainfall total, even with 18 hours.
    daily = daily.withColumn("rain_total", F.when(F.col("rain_observed_count") == 24, F.col("rain_sum_observed")))
    modes = (cleaned.filter("wd is not null").groupBy("station", "event_date", "wd").count()
             .withColumn("rank", F.row_number().over(Window.partitionBy("station", "event_date").orderBy(F.desc("count"), "wd")))
             .filter("rank = 1").select("station", "event_date", F.col("wd").alias("wd_mode_observed")))
    return (daily.join(modes, ["station","event_date"], "left")
            .withColumn("wd_mode", F.when(F.col("wd_observed_count") >= min_hours, F.col("wd_mode_observed")))
            .withColumn("calendar_month", F.month("event_date"))
            .withColumn("month_sin", F.sin(2*F.lit(3.141592653589793)*F.month("event_date")/12))
            .withColumn("month_cos", F.cos(2*F.lit(3.141592653589793)*F.month("event_date")/12)))


def label_daily(daily, min_hours=18, threshold=75.0):
    """Keep all days; only label_status=eligible may train or evaluate a model.

    Labels require the next calendar day and stay within the feature day's split.
    Splits are fixed against the documented full period, not recomputed after filtering.
    """
    future = daily.select("station", F.date_sub("event_date", 1).alias("event_date"),
                          F.col("event_date").alias("target_date"),
                          F.col("pm25_mean_observed").alias("target_pm25_mean_observed"),
                          F.col("pm25_observed_count").alias("target_pm25_observed_count"))
    joined = daily.join(future, ["station","event_date"], "left").withColumn("split", split_for_date(F.col("event_date")))
    joined = joined.withColumn("label_status",
        F.when(F.col("target_date").isNull(), "missing_next_day")
         .when(split_for_date(F.col("target_date")) != F.col("split"), "crosses_split_boundary")
         .when(F.col("target_pm25_observed_count") < min_hours, "insufficient_target_coverage")
         .otherwise("eligible"))
    return joined.withColumn("label", F.when(F.col("label_status") == "eligible", (F.col("target_pm25_mean_observed") > threshold).cast("double")))


def daily_report(daily, labeled, min_hours):
    coverage = daily.groupBy("pm25_observed_count").count().orderBy("pm25_observed_count").collect()
    splits = labeled.groupBy("split").agg(F.min("event_date").alias("first_date"), F.max("event_date").alias("last_date"),
                                         F.countDistinct("event_date").alias("days"), F.count("*").alias("rows")).collect()
    return {"station_days":daily.count(),"min_daily_hours":min_hours,
            "coverage_rule":"At least min_daily_hours for daily means, wind mode and target. Rain total requires all 24 hours.",
            "pm25_coverage_histogram":[r.asDict() for r in coverage],
            "splits":[r.asDict() for r in splits],
            "label_status_counts":[r.asDict() for r in labeled.groupBy("split","label_status").count().orderBy("split","label_status").collect()],
            "class_counts":[r.asDict() for r in labeled.filter("label_status = 'eligible'").groupBy("split","label").count().orderBy("split","label").collect()]}
