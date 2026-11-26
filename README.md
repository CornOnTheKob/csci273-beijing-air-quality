# Beijing air quality pipeline (CSCI 273 final project)

PySpark pipeline for the UCI Beijing Multi-Site Air Quality dataset. It validates the 12 station CSVs, builds daily station summaries and next-day PM2.5 labels, fits a custom and a baseline imputer on training data only, and writes date-partitioned outputs with read-back checks. The ML model and the EC2 run are the next stage.

## Setup

Python 3.11, PySpark 3.5.2 and Java 17 (Spark 3.5 does not support newer Java versions).

```bash
cd final-proj-files
python3 -m venv env
source env/bin/activate
pip install -r requirements.txt
export JAVA_HOME=$(/usr/libexec/java_home -v 17)   # macOS; repeat in every new terminal
python print_versions.py                           # expect Spark 3.5.2, Hadoop 3.3.4
```

## Run locally

```bash
python cleaning.py                                    # inspect the data: prints sections [1]-[8], saves nothing
python cleaning.py --full-pipeline --run-id local-001 # full run, saved to out/runs/local-001/ (~2 min)
python view_results.py                                # summary of the latest saved run
python -m pytest                                      # 11 small correctness tests
```

The data folder defaults to `../beijing+multi+site+air+quality+data/PRSA_Data_20130301-20170228`; pass `--source` to change it. Without `--run-id`, the run is named after its start time, e.g. `run-2026-11-27_01-30-15`. An existing run folder is always refused, so runs never overwrite each other. A run folder without `RUN_COMPLETE.json` is incomplete.

Optional settings: `--min-daily-hours` (default 18), `--min-group-days` (default 10) and `--threshold` (default 75 µg/m³).

## Run on EC2

Use only the assigned buckets and the supplied authentication; never put keys in files. `hadoop-aws` must match the Hadoop version printed by `print_versions.py` (3.3.4 for PySpark 3.5.2).

```bash
spark-submit --packages org.apache.hadoop:hadoop-aws:3.3.4 \
  cleaning.py --full-pipeline \
  --source s3a://SOURCE_BUCKET/TEAM/raw/beijing_air_quality/ \
  --destination s3a://DESTINATION_BUCKET/TEAM/runs/ \
  --run-id ec2-001
aws s3 ls s3://DESTINATION_BUCKET/TEAM/runs/ec2-001/ --recursive
```

A different PySpark version prints a warning and continues; `reports/data_quality.json` records the versions actually used. Save the actual command, the EC2 log and the S3 listing.

## Files

| File | What it does |
| --- | --- |
| `cleaning.py` | Entry point. Reads and validates the CSVs, then writes and reads back the outputs. |
| `daily_features.py` | Daily station summaries, next-day labels and the train/validation/test split |
| `preprocessing.py` | `DailyImputer`: custom (station + month mean) and baseline (global mean) imputers |
| `eda.py` | Missingness, gap and suspicious-value reports |
| `view_results.py` | Prints a summary of the latest saved run |
| `print_versions.py` | Prints the Python, Java, Spark and Hadoop versions |
| `tests/` | 11 small, hand-computable correctness tests |

## Outputs

```text
out/runs/RUN_ID/
  cleaned/year=YYYY/month=MM/day=DD/      valid hourly rows
  aggregates/year=YYYY/month=MM/day=DD/   daily summaries of observed values
  processed/year=YYYY/month=MM/day=DD/    daily features, both imputations and labels
  rejected/                               rejected lines with reasons
  reports/data_quality.json               counts, missingness, splits, imputation, read-back, versions
  reports/aggregation_plan.txt            explain("formatted") of the daily aggregation
  reports/cleaning_quality.json, reports/eda/*.json
  RUN_STARTED, RUN_COMPLETE.json
```

For the ML stage: train only on `processed` rows where `label_status = 'eligible'`, and use either the custom `*_filled` columns or the `*_baseline_filled` columns, never both. Never use `label`, `target_*`, `label_status` or source identifiers as features. Split dates: train through 2015-07-25, validation through 2016-05-12, test through 2017-02-28. The ML stage adds `predictions/` and `reports/metrics.json`.

The cleaning rules, timestamp policy, imputer design and limitations are explained in the report, `[Final Report] Abarca-Cano_CSCI 273.docx`.

## Data source

Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G (CC BY 4.0).

Download from https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data, extract `PRSA2017_Data_20130301-20170228.zip`, and upload only the 12 `PRSA_Data_*.csv` files. Data and outputs stay out of Git.

Verified local run: `out/runs/local-review-004/` (420,768 hourly rows, 17,532 daily rows, 115 s).
