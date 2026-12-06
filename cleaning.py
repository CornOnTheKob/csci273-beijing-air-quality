"""Run python cleaning.py to inspect the hourly dataset."""
from __future__ import annotations

import argparse
import io
import json
import platform
import re
import time
import warnings
import pyspark
from contextlib import redirect_stdout
from datetime import date, datetime
from pathlib import Path
from typing import NamedTuple

from pyspark.sql import DataFrame, SparkSession, Window, functions as F, types as T

# Local copy laid out like the S3 source prefix: <project>/raw/beijing_air_quality/PRSA_Data_*.csv
DATA_FOLDER = Path(__file__).resolve().parent.parent / "raw" / "beijing_air_quality"
RAW_COLUMNS = ["No", "year", "month", "day", "hour", "PM2.5", "PM10", "SO2", "NO2", "CO", "O3",
               "TEMP", "PRES", "DEWP", "RAIN", "wd", "WSPM", "station"]
RAW_SCHEMA = T.StructType([T.StructField(c, T.StringType()) for c in RAW_COLUMNS])
READ_SCHEMA = T.StructType(RAW_SCHEMA.fields + [T.StructField("raw_record", T.StringType())])
NUMERIC_COLUMNS = dict(zip(
    ["PM2.5", "PM10", "SO2", "NO2", "CO", "O3", "TEMP", "PRES", "DEWP", "RAIN", "WSPM"],
    ["pm25", "pm10", "so2", "no2", "co", "o3", "temp", "pres", "dewp", "rain", "wspm"]))
FEATURE_COLUMNS = list(NUMERIC_COLUMNS.values()) + ["wd"]
NONNEGATIVE = {"pm25", "pm10", "so2", "no2", "co", "o3", "rain", "wspm"}
STATIONS = ["Aotizhongxin", "Changping", "Dingling", "Dongsi", "Guanyuan", "Gucheng",
            "Huairou", "Nongzhanguan", "Shunyi", "Tiantan", "Wanliu", "Wanshouxigong"]
WIND_DIRECTIONS = ["N", "NNE", "NE", "ENE", "E", "ESE", "SE", "SSE", "S", "SSW", "SW", "WSW", "W", "WNW", "NW", "NNW"]
START_DATE, END_DATE = date(2013, 3, 1), date(2017, 2, 28)
EXPECTED_HOURS = ((END_DATE - START_DATE).days + 1) * 24
EXPECTED_PYSPARK = "3.5.2"


def check_pyspark_version():
    # > The course pins 3.5.2, but the instructor's EC2 environment wins
    # >> Warn instead of stopping; data_quality.json records the actual versions
    if pyspark.__version__ != EXPECTED_PYSPARK:
        warnings.warn(f"Expected PySpark {EXPECTED_PYSPARK} (course pin), found {pyspark.__version__}. "
                      "Continuing; record the actual versions in the report.", stacklevel=2)
        return False
    return True


HADOOP_AWS_PACKAGE = "org.apache.hadoop:hadoop-aws:3.3.4"   # must match the Hadoop bundled with PySpark 3.5.2


def s3a_options(environ=None):
    """S3A connector settings. Credentials are never set here: the AWS SDK default chain
    reads AWS_ACCESS_KEY_ID / AWS_SECRET_ACCESS_KEY / AWS_SESSION_TOKEN, AWS_PROFILE or an
    EC2 instance role. AWS_ENDPOINT_URL (optional) points S3A at a local emulator."""
    import os
    environ = os.environ if environ is None else environ
    options = {"spark.jars.packages": HADOOP_AWS_PACKAGE,
               "spark.hadoop.fs.s3a.impl": "org.apache.hadoop.fs.s3a.S3AFileSystem",
               "spark.hadoop.fs.s3a.aws.credentials.provider": "com.amazonaws.auth.DefaultAWSCredentialsProviderChain"}
    region = environ.get("AWS_REGION") or environ.get("AWS_DEFAULT_REGION")
    if region:
        options["spark.hadoop.fs.s3a.endpoint.region"] = region
    endpoint = environ.get("AWS_ENDPOINT_URL")
    if endpoint:
        options.update({"spark.hadoop.fs.s3a.endpoint": endpoint,
                        "spark.hadoop.fs.s3a.path.style.access": "true",
                        "spark.hadoop.fs.s3a.connection.ssl.enabled": str(endpoint.startswith("https")).lower()})
    return options


def build_spark(master=None, s3=False):
    check_pyspark_version()
    import os
    builder = (SparkSession.builder.appName("beijing-air-quality")
               # Default 1g driver heap runs out during model fitting; override with SPARK_DRIVER_MEMORY.
               .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "4g"))
               .config("spark.sql.session.timeZone", "Asia/Shanghai")
               .config("spark.sql.shuffle.partitions", "8")
               .config("spark.ui.showConsoleProgress", "false")
               .config("spark.sql.ansi.enabled", "false"))
    if s3:
        for key, value in s3a_options().items():
            builder = builder.config(key, value)
    spark = (builder.master(master) if master else builder).getOrCreate()
    if spark.version != pyspark.__version__:
        actual = spark.version
        spark.stop()
        raise RuntimeError(f"Spark JVM {actual} does not match PySpark {pyspark.__version__}; check SPARK_HOME")
    return spark


def read_raw(spark, source, expected_stations=STATIONS):
    # > Read the station CSVs as text with an explicit schema
    # >> enforceSchema=false: every file's header must match RAW_COLUMNS
    # >> a line with the wrong number of fields is kept in raw_record and flagged
    raw = (spark.read
           .option("header", "true")
           .option("enforceSchema", "false")
           .option("pathGlobFilter", "PRSA_Data_*.csv")
           .option("mode", "PERMISSIVE")
           .option("columnNameOfCorruptRecord", "raw_record")
           .option("escape", '"')
           .schema(READ_SCHEMA)
           .csv(source))

    expected = {f"PRSA_Data_{s}_20130301-20170228.csv" for s in expected_stations}
    found = [path.rsplit("/", 1)[-1] for path in raw.inputFiles()]
    if set(found) != expected or len(found) != len(expected):
        raise ValueError(f"Station file manifest mismatch: missing={sorted(expected-set(found))}, "
                         f"unexpected={sorted(set(found)-expected)}, files={len(found)}")

    raw = (raw.withColumn("source_file", F.input_file_name())
              .withColumn("structural_error", F.col("raw_record").isNotNull())
              .cache())
    try:
        raw.count()   # the header check runs while the files are read
    except Exception as error:
        raw.unpersist()
        if "header" in str(error).lower():
            raise ValueError(f"Unexpected CSV header: {str(error).splitlines()[0]}") from error
        raise
    return raw


def clean_text(name):
    # > NA / blank --> null
    text = F.trim(F.col(f"`{name}`"))
    return F.when(~text.isin("NA", ""), text)


def clean_integer(name):
    # > Accept whole-number text only; 2014.9 should not become 2014
    text = clean_text(name)
    return F.when(text.rlike(r"^[0-9]+$"), text.cast("int"))


def clean_number(name):
    # > Text --> double
    # >> NaN and infinity --> null
    number = clean_text(name).cast("double")
    return F.when(number.isNotNull() & ~F.isnan(number) & (F.abs(number) != F.lit(float("inf"))), number)


def measurement(name, output):
    # > Check the measurement's valid range
    # >> Negative temperature is valid; negative rain is not
    number = clean_text(name).cast("double")
    valid = number.isNotNull() & ~F.isnan(number) & (F.abs(number) != float("inf"))
    if output in NONNEGATIVE:
        valid = valid & (number >= 0)
    elif output == "pres":
        valid = valid & (number > 0)
    return F.when(valid, number)


def numeric_issue(name, output):
    text, cast = clean_text(name), clean_text(name).cast("double")
    invalid_domain = cast < 0 if output in NONNEGATIVE else cast <= 0 if output == "pres" else F.lit(False)
    return (F.when(text.isNull(), "missing").when(cast.isNull(), "unparseable")
            .when(F.isnan(cast) | (F.abs(cast) == float("inf")), "non_finite")
            .when(invalid_domain, "out_of_domain"))


class CleanResult(NamedTuple):
    valid: DataFrame
    rejected: DataFrame


def clean(raw, expected_stations=STATIONS):
    # > Parse the readings, then check station, date and hour
    # >> Malformed lines keep their original CSV text in raw_record
    wd = F.upper(clean_text("wd"))
    parsed = raw.select("source_file", "raw_record", "structural_error",
        clean_text("station").alias("station"), clean_integer("No").alias("source_row_no"),
        *[clean_integer(c).alias(c) for c in ["year", "month", "day", "hour"]],
        *[measurement(r,c).alias(c) for r,c in NUMERIC_COLUMNS.items()],
        *[numeric_issue(r,c).alias(c+"_issue") for r,c in NUMERIC_COLUMNS.items()],
        F.when(wd.isin(WIND_DIRECTIONS), wd).alias("wd"),
        F.when(wd.isNull(), "missing").when(~wd.isin(WIND_DIRECTIONS), "invalid_category").alias("wd_issue"),
        F.sha2(F.to_json(F.struct(*[clean_text(c).alias(str(i)) for i,c in enumerate(list(NUMERIC_COLUMNS)+["wd"])]),
                        {"ignoreNullFields":"false"}), 256).alias("measurement_signature"))
    parsed = (parsed.withColumn("event_date", F.make_date("year", "month", "day"))
              .withColumn("event_ts", F.expr("make_timestamp_ntz(year, month, day, hour, 0, 0)"))
              .withColumn("filename_station", F.regexp_extract("source_file", r"PRSA_Data_([^/]+)_20130301-20170228\.csv$", 1)))
    reason = (F.when(F.col("structural_error"), "malformed_csv")
              .when(F.col("station").isNull(), "missing_station")
              .when(~F.col("station").isin(list(expected_stations)), "unknown_station")
              .when(F.col("station") != F.col("filename_station"), "station_filename_mismatch")
              .when(F.col("source_row_no").isNull() | (F.col("source_row_no") < 1), "invalid_row_number")
              .when(F.col("year").isNull() | F.col("month").isNull() | F.col("day").isNull() | F.col("hour").isNull(), "invalid_time_integer")
              .when(F.col("event_date").isNull(), "invalid_date")
              .when(~F.col("hour").between(0, 23), "invalid_hour")
              .when(~F.col("event_date").between(F.lit(START_DATE), F.lit(END_DATE)), "outside_period")
              .when(F.col("event_ts").isNull(), "invalid_timestamp"))
    parsed = parsed.withColumn("reject_reason", reason)
    candidates = parsed.filter("reject_reason is null")
    keys = ["station", "event_ts"]
    variants = candidates.groupBy(*keys).agg(F.countDistinct("measurement_signature").alias("variants"))
    # > Same station + hour: keep one identical copy
    # >> Different measurements for that hour --> reject all conflicting copies
    ranked = (candidates.join(variants, keys).withColumn("copy_number", F.row_number().over(
        Window.partitionBy(*keys).orderBy("source_file", "source_row_no")))
        .withColumn("reject_reason", F.when(F.col("variants") > 1, "conflicting_station_hour")
                    .when(F.col("copy_number") > 1, "duplicate_identical")))
    rejected = parsed.filter("reject_reason is not null").unionByName(
        ranked.filter("reject_reason is not null").select(*parsed.columns))
    valid = (ranked.filter("reject_reason is null").drop("variants", "copy_number", "reject_reason", "measurement_signature", "structural_error", "filename_station", "raw_record")
             .withColumn("flag_pm25_gt_pm10", F.coalesce(F.col("pm25") > F.col("pm10"), F.lit(False)))
             .withColumn("flag_dewp_gt_temp", F.coalesce(F.col("dewp") > F.col("temp"), F.lit(False))))
    return CleanResult(valid, rejected)


def missing_summary(df, columns):
    row = df.agg(F.count("*").alias("rows"), *[F.count(F.when(F.col(c).isNull(), 1)).alias(c) for c in columns]).first()
    return {c: {"missing": row[c], "rate": row[c]/row.rows if row.rows else None} for c in columns}


def coverage(cleaned, expected_stations=STATIONS):
    expected = cleaned.sparkSession.createDataFrame([(s,) for s in expected_stations], "station string")
    return (expected.join(cleaned.groupBy("station").agg(F.countDistinct("event_ts").alias("hours")), "station", "left")
            .fillna({"hours":0}).withColumn("missing_hours", F.lit(EXPECTED_HOURS)-F.col("hours")))


def quality_report(raw, result):
    valid, rejected = result
    raw_count, valid_count = raw.count(), valid.count()
    reasons = {r.reject_reason:r['count'] for r in rejected.groupBy("reject_reason").count().collect()}
    if raw_count != valid_count + sum(reasons.values()):
        raise RuntimeError("Input/valid/rejected row counts do not reconcile")
    span = valid.agg(F.min("event_date").alias("first_date"), F.max("event_date").alias("last_date"), F.countDistinct("event_date").alias("days")).first().asDict()
    issues = valid.agg(*[F.count(F.when(F.col(c+"_issue").isin("unparseable", "non_finite", "out_of_domain", "invalid_category"),1)).alias(c) for c in FEATURE_COLUMNS]).first().asDict()
    flags = valid.agg(F.sum(F.col("flag_pm25_gt_pm10").cast("long")).alias("pm25_gt_pm10"), F.sum(F.col("flag_dewp_gt_temp").cast("long")).alias("dewp_gt_temp")).first().asDict()
    return {"counts":{"input":raw_count,"valid":valid_count,"rejected":sum(reasons.values()),"rejected_by_reason":reasons,"reconciles":True},
            "source_manifest":[r.asDict() for r in raw.groupBy("source_file").count().orderBy("source_file").collect()],
            "date_range":span, "coverage":[r.asDict() for r in coverage(valid).orderBy("station").collect()],
            "missing_before_imputation":missing_summary(valid, FEATURE_COLUMNS),
            "invalid_measurements_on_valid_rows":issues, "suspicious_flags":flags,
            "rows_with_any_missing":valid.filter(" OR ".join(c+" is null" for c in FEATURE_COLUMNS)).count(),
            "timestamp_policy":"Beijing local wall-clock time assumed; event_ts timestamp_ntz; no UTC conversion.",
            "duplicate_policy":"Quarantine all conflicting station-hour records; keep the lowest source_row_no among identical measurement copies."}


def partition_by_date(df):
    return (df.withColumn("year", F.date_format("event_date", "yyyy"))
            .withColumn("month", F.date_format("event_date", "MM"))
            .withColumn("day", F.date_format("event_date", "dd")))


def write_text(spark, path, text):
    jpath = spark._jvm.org.apache.hadoop.fs.Path(path)
    fs = jpath.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    fs.mkdirs(jpath.getParent())
    stream = fs.create(jpath, False)
    try:
        stream.write(bytearray(text.encode("utf-8")))
    finally:
        stream.close()


def reserve_run(spark, destination, run_id):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", run_id):
        raise ValueError("run-id must be 1-80 letters/digits/underscores/hyphens, starting with a letter or digit")
    path = f"{destination.rstrip('/')}/{run_id}"
    jpath = spark._jvm.org.apache.hadoop.fs.Path(path)
    fs = jpath.getFileSystem(spark.sparkContext._jsc.hadoopConfiguration())
    if fs.exists(jpath):
        raise FileExistsError(f"Run already exists; choose a new run-id: {path}")
    write_text(spark, path+"/RUN_STARTED", "This run is incomplete until RUN_COMPLETE.json exists.\n")
    return path


def write_table(df, path, partitioned=True):
    """Read every output back, compare count/types and actual partition folder names."""
    spark = df.sparkSession
    if partitioned and df.filter("event_date is null").limit(1).count():
        raise ValueError("Null event dates cannot be partitioned")
    output = partition_by_date(df) if partitioned else df
    writer = output.repartition(4, "event_date").write if partitioned else output.write
    writer = writer.mode("errorifexists")
    (writer.partitionBy("year","month","day") if partitioned else writer).parquet(path)
    old = spark.conf.get("spark.sql.sources.partitionColumnTypeInference.enabled")
    try:
        spark.conf.set("spark.sql.sources.partitionColumnTypeInference.enabled", "false")
        loaded = spark.read.parquet(path)
        expected, actual = df.count(), loaded.count()
        if expected != actual or dict(output.dtypes) != dict(loaded.dtypes):
            raise RuntimeError(f"Read-back mismatch: {path}")
        files = loaded.inputFiles()
        if partitioned and any(not re.search(r"/year=\d{4}/month=\d{2}/day=\d{2}/", f) for f in files):
            raise RuntimeError(f"Invalid partition folder names: {path}")
        return {"rows":actual, "schema_matches":True, "partition_names_checked":partitioned, "part_files":len(files)}
    finally:
        spark.conf.set("spark.sql.sources.partitionColumnTypeInference.enabled", old)


def around_max(df, column, hours=3):
    # > Rows where a column hits its maximum, plus the hours just before and after
    peak = df.agg(F.max(column).alias("peak")).first().peak
    hits = (df.filter(F.col(column) == peak)
            .agg(F.count("*").alias("rows"), F.min("event_ts").alias("first"),
                 F.max("event_ts").alias("last"), F.collect_set("station").alias("stations"))
            .first())
    window = (F.col("station").isin(hits.stations)
              & F.expr(f"event_ts between timestamp_ntz'{hits.first}' - interval {hours} hours "
                       f"and timestamp_ntz'{hits.last}' + interval {hours} hours"))
    return peak, hits, df.filter(window)


def inspect_dataset(source):
    spark = build_spark()
    spark.sparkContext.setLogLevel("ERROR")
    try:
        # [1] Raw data
        # > Read the 12 station CSVs, then show the count, top rows and schema
        # >> Columns start as strings so we can check values before casting
        print("\n[1] Raw data", flush=True)
        print("Source:", source, flush=True)
        df_raw = read_raw(spark, source).cache()
        print(f"Raw records: {df_raw.count():,}")
        print("First 5 source rows (original CSV columns):")
        df_raw_sample = df_raw.orderBy("source_file", F.col("No").cast("int")).select(
            *[F.col(f"`{name}`") for name in RAW_COLUMNS]
        )
        df_raw_sample.show(5, truncate=False)
        print("Raw schema (strings before explicit parsing):")
        df_raw.select(*[F.col(f"`{c}`") for c in RAW_COLUMNS]).printSchema()

        # [2] Raw missing markers
        # > Count NA, blanks and nulls in the original measurements
        # >> These are missing readings, not zero values
        print("\n[2] Raw missing markers", flush=True)
        print("Counts before cleaning; blanks and CSV nulls are grouped together.")
        raw_measurements = list(NUMERIC_COLUMNS) + ["wd"]
        marker_checks = []

        for index, name in enumerate(raw_measurements):
            value = F.trim(F.col(f"`{name}`"))
            marker_checks.append(
                F.count(F.when(value == "NA", 1)).alias(f"na_{index}")
            )
            marker_checks.append(
                F.count(F.when(value.isNull() | (value == ""), 1)).alias(f"blank_{index}")
            )

        marker_counts = df_raw.agg(*marker_checks).first()
        marker_rows = []
        for index, name in enumerate(raw_measurements):
            marker_rows.append((name, marker_counts[f"na_{index}"], marker_counts[f"blank_{index}"]))

        df_missing_markers = spark.createDataFrame(
            marker_rows,
            "column string, NA_markers long, blank_or_null long"
        )
        df_missing_markers.show(12, truncate=False)

        # [3] Cleaning and schema
        # > Apply the cleaning rules, then show the updated types and rows
        # >> Valid rows and rejected rows are kept separately
        print("\n[3] Cleaning and schema", flush=True)
        result = clean(df_raw)
        df_clean = result.valid
        df_rejected = result.rejected
        df_clean.cache()
        df_rejected.cache()
        display_columns = ["station", "source_row_no", "event_ts", "event_date", "hour", *FEATURE_COLUMNS]
        df_clean.select(*display_columns).printSchema()
        print("First 5 cleaned rows:")
        df_clean_sample = df_clean.orderBy("station", "event_ts").select(
            *display_columns
        )
        df_clean_sample.show(5, truncate=False)

        # [4] Validation and duplicates
        # > Check input = valid + rejected, then show rejection reasons
        # >> A bad measurement can become null without rejecting the whole row
        print("\n[4] Validation and duplicates", flush=True)
        report = quality_report(df_raw, result)
        for name in ["input", "valid", "rejected"]:
            print(f"{name.capitalize()} records: {report['counts'][name]:,}")
        print("Counts reconcile:", report['counts']['reconciles'])
        print("Rejected includes identical duplicate copies and all conflicting copies.")
        df_rejection_summary = df_rejected.groupBy("reject_reason").count()
        df_rejection_summary.orderBy("reject_reason").show(truncate=False)
        if report['counts']['rejected']:
            df_rejected.select("source_file", "source_row_no", "reject_reason", "raw_record").show(5, truncate=70)
        print("Invalid measurement counts (converted to null on otherwise valid rows):")
        df_invalid_values = spark.createDataFrame(
            list(report['invalid_measurements_on_valid_rows'].items()),
            "column string, invalid_values long"
        )
        df_invalid_values.show(12, truncate=False)

        # [5] Date coverage and missing hours
        # > Check the date range and expected hours for every station
        # >> A missing hourly row is different from a null measurement
        print("\n[5] Date coverage and missing hours", flush=True)
        print("Date range:", report['date_range'])
        df_coverage = coverage(df_clean).orderBy("station")
        df_coverage.show(12, truncate=False)

        # [6] Missing values after cleaning — before imputation
        # > Show missing counts and percentages after cleaning
        # >> Also group by station to see where readings are missing
        print("\n[6] Missing values after cleaning — before imputation", flush=True)
        missing_rows = []
        for name, values in report['missing_before_imputation'].items():
            percent = round(100 * values['rate'], 2) if values['rate'] is not None else None
            missing_rows.append((name, values['missing'], percent))

        df_missing_summary = spark.createDataFrame(
            missing_rows,
            "column string, missing_count long, missing_percent double"
        )
        df_missing_summary.show(12, truncate=False)
        print(f"Rows with at least one missing measurement: {report['rows_with_any_missing']:,}")
        print("Missing measurements by station:")
        df_missing_by_station = df_clean.groupBy("station").agg(
            *[F.count(F.when(F.col(name).isNull(), 1)).alias(name)
              for name in FEATURE_COLUMNS]
        )
        df_missing_by_station.orderBy("station").show(12, truncate=False)

        # [7] Numeric summary
        # > Show count, mean, spread, quartiles and extremes
        # >> Suspicious values are flagged; they are not automatically removed
        print("\n[7] Numeric summary", flush=True)
        df_summary = df_clean.select(*NUMERIC_COLUMNS.values()).summary(
            "count", "mean", "stddev", "min", "25%", "50%", "75%", "max"
        )
        df_summary.show(truncate=False)
        print("Wind direction counts (NULL means missing):")
        df_wind_counts = df_clean.groupBy("wd").count()
        df_wind_counts.orderBy(F.desc("count")).show(17, truncate=False)
        print("Suspicious relationships (flagged, not removed):", report['suspicious_flags'])

        # [8] Suspicious values
        # > Look behind the max row in [7]: which readings, where and when
        # >> Flagged for review; nothing here is removed
        print("\n[8] Suspicious values", flush=True)
        print("Highest values per pollutant (a repeated round maximum can mean a reporting limit):")
        top_rows = []
        for name in ["pm25", "pm10", "so2", "no2", "co", "o3"]:
            df_top = df_clean.filter(F.col(name).isNotNull()).groupBy(name).count().orderBy(F.desc(name)).limit(4)
            for row in df_top.collect():
                top_rows.append((name, float(row[name]), row["count"]))
        df_top_values = spark.createDataFrame(top_rows, "column string, value double, rows long")
        df_top_values.show(24, truncate=False)

        peak, hits, df_o3_episode = around_max(df_clean, "o3")
        stations = ", ".join(hits.stations)
        print(f"O3 at its maximum ({peak:g}): {hits.rows} readings at {stations}, {hits.first} to {hits.last}.")
        print("Hour by hour, including 3 hours before and after:")
        df_o3_episode.select("station", "event_ts", "hour", "o3", "no2", "temp").orderBy("event_ts").show(60, truncate=False)

        print(f"Average O3 by hour at {stations} (its normal daily cycle, for comparison):")
        df_o3_by_hour = (df_clean.filter(F.col("station").isin(hits.stations))
                         .groupBy("hour").agg(F.round(F.avg("o3"), 1).alias("avg_o3")).orderBy("hour"))
        df_o3_by_hour.show(24, truncate=False)

        peak, hits, df_pm25_episode = around_max(df_clean, "pm25")
        print(f"PM2.5 at its maximum ({peak:g}): {hits.rows} reading at {', '.join(hits.stations)}, {hits.first}.")
        print("Hour by hour, including 3 hours before and after:")
        df_pm25_episode.select("station", "event_ts", "pm25", "pm10").orderBy("event_ts").show(20, truncate=False)

        print(f"PM2.5 > PM10 (flag_pm25_gt_pm10): {report['suspicious_flags']['pm25_gt_pm10']:,} rows. Largest differences:")
        df_pm25_gt_pm10 = (df_clean.filter("flag_pm25_gt_pm10")
                           .withColumn("difference", F.col("pm25") - F.col("pm10"))
                           .orderBy(F.desc("difference")))
        df_pm25_gt_pm10.select("station", "event_ts", "pm25", "pm10", "difference").show(5, truncate=False)
        print("All of these are kept and flagged; no IQR or z-score removal is applied.")
        print("\nDone. These tables describe the observed hourly data. No imputation or ML was run.", flush=True)
    finally:
        spark.stop()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_source", nargs="?", help=argparse.SUPPRESS)
    parser.add_argument("--source", default=None)
    parser.add_argument("--full-pipeline", action="store_true", help="Optional later stage: daily features, fitted imputers and saved outputs")
    parser.add_argument("--destination", default=str(Path(__file__).resolve().parent / "out/runs"))
    parser.add_argument("--run-id", default=None, help="Output folder name; defaults to run-YYYY-MM-DD_HH-MM-SS (start time)")
    parser.add_argument("--min-daily-hours", type=int, default=18)
    parser.add_argument("--min-group-days", type=int, default=10)
    parser.add_argument("--threshold", type=float, default=75.0, help="Project-defined next-day PM2.5 threshold in ug/m3")
    args = parser.parse_args(argv)
    if not args.full_pipeline:
        inspect_dataset(args.source or args.legacy_source or str(DATA_FOLDER))
        return
    if args.run_id is None:
        # > Name the run after its start time, e.g. run-2026-11-27_01-30-15
        # >> sorts in time order; an existing folder is still refused
        args.run_id = "run-" + datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    if not 1 <= args.min_daily_hours <= 24 or args.min_group_days < 1:
        parser.error("min-daily-hours must be 1..24; min-group-days must be positive")
    if not 0 < args.threshold < float("inf"):
        parser.error("threshold must be positive and finite")
    from daily_features import build_daily, label_daily, daily_report
    from eda import write_eda
    from preprocessing import fit_preprocessors
    from model import run_models
    source = args.source or args.legacy_source or str(DATA_FOLDER)
    spark = build_spark(s3=any(str(p).startswith("s3a://") for p in (source, args.destination)))
    spark.sparkContext.setLogLevel("WARN")
    started = time.monotonic()
    try:
        run = reserve_run(spark, args.destination, args.run_id)
        print(f"Saving this run to: {run}", flush=True)
        print("[1/6] Reading and validating the station files...", flush=True)
        raw = read_raw(spark, source).cache()
        result = clean(raw)
        result.valid.cache()
        result.rejected.cache()
        report = quality_report(raw, result)
        write_text(spark, run+"/reports/cleaning_quality.json", json.dumps(report, indent=2, default=str, allow_nan=False))
        if report['counts']['valid'] == 0 or any(r['hours'] == 0 for r in report['coverage']):
            raise ValueError("No valid records or an entirely absent station; inspect cleaning_quality.json")
        print(f"[2/6] Building daily summaries from {report['counts']['valid']:,} valid hourly records...", flush=True)
        daily = build_daily(result.valid, args.min_daily_hours).cache()
        labeled = label_daily(daily, args.min_daily_hours, args.threshold).cache()
        print("[3/6] Fitting training-only imputers and preparing daily features...", flush=True)
        processed, imputation_report = fit_preprocessors(labeled, args.min_group_days)
        processed = processed.cache()
        report['daily'] = daily_report(daily, labeled, args.min_daily_hours)
        report['imputation'] = imputation_report
        print("[4/6] Calculating missingness, outages and EDA summaries...", flush=True)
        report['eda'] = write_eda(result.valid, daily, run)
        buffer = io.StringIO()
        with redirect_stdout(buffer):
            daily.explain("formatted")
        write_text(spark, run+"/reports/aggregation_plan.txt", buffer.getvalue())
        print("[5/6] Choosing the classifier on validation, then scoring the test split once...", flush=True)
        predictions, metrics = run_models(processed)
        print("[6/6] Saving tables and reading them back to verify the results...", flush=True)
        report['readback'] = {"cleaned":write_table(result.valid, run+"/cleaned"),
                              "aggregates":write_table(daily, run+"/aggregates"),
                              "processed":write_table(processed, run+"/processed"),
                              "predictions":write_table(predictions, run+"/predictions"),
                              "rejected":write_table(result.rejected, run+"/rejected", False)}
        metrics['run_id'] = args.run_id
        write_text(spark, run+"/reports/metrics.json", json.dumps(metrics, indent=2, default=str, allow_nan=False))
        report['configuration'] = {**vars(args), "source":source,
                                   "s3a":{k:v for k,v in spark.sparkContext.getConf().getAll() if "s3a" in k or k == "spark.jars.packages"}}
        report['versions'] = {"python":platform.python_version(),"spark":spark.version,
                              "java":spark._jvm.java.lang.System.getProperty("java.version"),
                              "hadoop":spark._jvm.org.apache.hadoop.util.VersionInfo.getVersion()}
        report['runtime_seconds'] = round(time.monotonic()-started, 2)
        report['status'] = "complete"
        write_text(spark, run+"/reports/data_quality.json", json.dumps(report, indent=2, default=str, allow_nan=False))
        write_text(spark, run+"/RUN_COMPLETE.json", json.dumps({"stage":"complete", "reports":["reports/data_quality.json", "reports/metrics.json"],
                                                                 "runtime_seconds":report['runtime_seconds']}))
        summary = {n: {k: metrics['imputer_comparison'][n]['test'][k] for k in ("accuracy", "weighted_f1")} for n in ("custom", "baseline")}
        summary['majority'] = {k: metrics['majority_baseline']['test'][k] for k in ("accuracy", "weighted_f1")}
        print(json.dumps({"run":run,"counts":report['counts'],"readback":report['readback'],
                          "chosen_model":metrics['model_selection']['chosen']['name'],"test_metrics":summary,
                          "runtime_seconds":report['runtime_seconds']}, indent=2, default=str))
        print(f"\nFinished. Results: {run}\nTo see the latest completed results, run: python view_results.py")
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
