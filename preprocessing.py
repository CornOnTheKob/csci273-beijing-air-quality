"""Training-fitted daily-feature imputers for use inside pyspark.ml.Pipeline.

Only scalar global statistics and small (12 stations x 12 months) tables are
learned. transform never derives statistics from validation/test observations.
The fitted model is in-memory; persistence is not implemented or required here.
"""
from pyspark.ml import Estimator, Model, Pipeline
from pyspark.sql import Window, functions as F
from cleaning import missing_summary
from daily_features import NUMERIC_FEATURES


def modes(dataset, keys):
    counts = dataset.filter("wd_mode is not null").groupBy(*keys, "wd_mode").count()
    order = Window.partitionBy(*keys).orderBy(F.desc("count"), "wd_mode") if keys else Window.orderBy(F.desc("count"), "wd_mode")
    return counts.withColumn("rank", F.row_number().over(order)).filter("rank = 1").drop("rank", "count")


class DailyImputer(Estimator):
    def __init__(self, numeric_columns=None, min_group_days=10, strategy="custom", suffix="_filled"):
        super().__init__()
        self.numeric_columns = list(NUMERIC_FEATURES if numeric_columns is None else numeric_columns)
        if min_group_days < 1 or strategy not in {"custom", "global"}:
            raise ValueError("Invalid imputation configuration")
        self.min_group_days, self.strategy, self.suffix = min_group_days, strategy, suffix

    def _fit(self, dataset):
        # Enforce the project's contract even if a caller accidentally passes all splits.
        if "split" not in dataset.columns or dataset.filter("split is null OR split != 'train'").limit(1).count():
            raise ValueError("Fit imputers on training rows only")
        if dataset.limit(1).count() == 0:
            raise ValueError("No training rows available for imputation")
        globals_ = dataset.agg(*[F.avg(c).alias(c) for c in self.numeric_columns]).first().asDict()
        available = [c for c in self.numeric_columns if globals_[c] is not None]
        if not available:
            raise ValueError("Every numeric feature is unobserved in training")
        grouped = dataset.groupBy("station", "calendar_month").agg(*[
            F.when(F.count(c) >= self.min_group_days, F.avg(c)).alias("__group_"+c) for c in available])
        # Materialize the bounded learned table, so later transforms only reuse values.
        grouped = dataset.sparkSession.createDataFrame(grouped.collect(), grouped.schema)
        mode_row = modes(dataset, []).first()
        global_mode = mode_row.wd_mode if mode_row else "unknown"
        grouped_modes = modes(dataset, ["station","calendar_month"]).withColumnRenamed("wd_mode", "__group_wd")
        grouped_modes = dataset.sparkSession.createDataFrame(grouped_modes.collect(), grouped_modes.schema)
        return DailyImputerModel(available, globals_, grouped, grouped_modes, global_mode,
                                 self.strategy, self.suffix,
                                 [c for c in self.numeric_columns if c not in available])


class DailyImputerModel(Model):
    def __init__(self, columns, globals_, grouped, grouped_modes, global_mode, strategy, suffix, dropped):
        super().__init__()
        self.columns, self.globals = columns, globals_
        self.grouped, self.grouped_modes, self.global_mode = grouped, grouped_modes, global_mode
        self.strategy, self.suffix, self.dropped = strategy, suffix, dropped

    def _transform(self, dataset):
        out = dataset
        if self.strategy == "custom":
            out = out.join(F.broadcast(self.grouped), ["station","calendar_month"], "left")
            out = out.join(F.broadcast(self.grouped_modes), ["station","calendar_month"], "left")
        for c in self.columns:
            group = F.col("__group_"+c) if self.strategy == "custom" else F.lit(None).cast("double")
            name = c+self.suffix
            out = (out.withColumn(name, F.coalesce(F.col(c), group, F.lit(self.globals[c])))
                   .withColumn(name+"_source", F.when(F.col(c).isNotNull(), "observed")
                               .when(group.isNotNull(), "station_month").otherwise("global"))
                   .withColumn(name+"_was_imputed", F.col(c).isNull()))
        group_wd = F.col("__group_wd") if self.strategy == "custom" else F.lit(None).cast("string")
        name = "wd_mode"+self.suffix
        out = (out.withColumn(name, F.coalesce(F.col("wd_mode"), group_wd, F.lit(self.global_mode)))
               .withColumn(name+"_source", F.when(F.col("wd_mode").isNotNull(), "observed")
                           .when(group_wd.isNotNull(), "station_month").otherwise("global" if self.global_mode != "unknown" else "unknown"))
               .withColumn(name+"_was_imputed", F.col("wd_mode").isNull()))
        return out.drop(*[c for c in out.columns if c.startswith("__group_")])


def fit_preprocessors(labeled, min_group_days=10):
    train = labeled.filter("split = 'train' AND label_status = 'eligible'").cache()
    try:
        custom = Pipeline(stages=[DailyImputer(min_group_days=min_group_days)]).fit(train)
        baseline = Pipeline(stages=[DailyImputer(strategy="global", suffix="_baseline_filled")]).fit(train)
        # Both use identical original features and training rows; custom output does
        # not become baseline input. No target/label column is part of either stage.
        processed = baseline.transform(custom.transform(labeled)).cache()
        model = custom.stages[0]
        report = {"fit_rows":train.count(), "fit_period":"training eligible station-days only",
                  "custom_rule":f"station/month mean with >= {min_group_days} observed training days; global training mean fallback",
                  "wind_rule":"training station/month mode; global training mode; unknown; alphabetical ties",
                  "baseline_rule":"global training mean and global training wind mode",
                  "dropped_all_null_training_features":model.dropped,
                  "numeric_features":model.columns,"custom_features":[c+"_filled" for c in model.columns],
                  "baseline_features":[c+"_baseline_filled" for c in model.columns],
                  "global_training_values":model.globals,"global_training_wind_mode":model.global_mode,
                  "missing_by_split":{}}
        for split in ["train","validation","test"]:
            part = processed.filter((F.col("split") == split) & (F.col("label_status") == "eligible"))
            report['missing_by_split'][split] = {
                "before":missing_summary(part, model.columns+["wd_mode"]),
                "custom_after":missing_summary(part, [c+"_filled" for c in model.columns+["wd_mode"]]),
                "baseline_after":missing_summary(part, [c+"_baseline_filled" for c in model.columns+["wd_mode"]])}
        report['fill_sources'] = [r.asDict() for r in processed.select("split", "label_status", F.explode(F.array(*[
            F.struct(F.lit(c).alias("feature"), F.col(c+"_filled_source").alias("source")) for c in model.columns+["wd_mode"]])).alias("fill"))
            .groupBy("split","label_status","fill.feature","fill.source").count().collect()]
        return processed, report
    finally:
        train.unpersist()
