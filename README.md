# Beijing air quality pipeline (CSCI 273 final project)

PySpark pipeline for the UCI Beijing Multi-Site Air Quality dataset. It reads the 12 station CSVs from S3, validates them, builds daily station summaries and next-day PM2.5 labels, fits a custom and a baseline imputer on training data only, trains and evaluates a next-day high-pollution classifier, and writes date-partitioned outputs back to S3 with read-back checks.

**Question:** using a station's readings up to the end of a day, will the next day's mean PM2.5 at that station be above 75 µg/m³ (China's 24-hour Grade II limit)?

**Repository:** https://github.com/CornOnTheKob/csci273-beijing-air-quality

## Setup

Python 3.11, PySpark 3.5.2 and Java 17 (Spark 3.5 does not support newer Java versions).

```bash
python3.11 -m venv env
source env/bin/activate
pip install -r requirements.txt
export JAVA_HOME=$(/usr/libexec/java_home -v 17)   # macOS; repeat in every new terminal
python print_versions.py                           # expect Spark 3.5.2, Hadoop 3.3.4
python -m pytest                                   # 16 small correctness tests (aggregation, imputer fallbacks, leakage, partition format, metrics)
```

Verified versions: Python 3.11.15, Java 17.0.20.1, Spark 3.5.2, Hadoop 3.3.4, hadoop-aws 3.3.4 + aws-java-sdk-bundle 1.12.262.

## Assessed run: S3 to S3

The instructor allowed running PySpark on our own computers (no larger EC2 instance was available), as long as Spark reads from and writes to S3 directly. The job never saves results locally for upload: every output and report is written by Spark/Hadoop straight to the `s3a://` destination.

| Item | Value |
| --- | --- |
| Region | `ap-northeast-1` (Asia Pacific, Tokyo) |
| Source | `s3://csci273-abarca-cano-finalproject-source/raw/beijing_air_quality/` |
| Destination | `s3://csci273-abarca-cano-finalproject-destination/runs/RUN_ID/` |

**1. Credentials.** Put the supplied credentials in the environment of the current shell only. Never write them into files, code, Git, screenshots or reports.

```bash
export AWS_ACCESS_KEY_ID=...   AWS_SECRET_ACCESS_KEY=...
export AWS_SESSION_TOKEN=...   # only for temporary credentials
export AWS_REGION=ap-northeast-1 AWS_DEFAULT_REGION=ap-northeast-1
aws sts get-caller-identity
```

**2. Upload the raw files (one time).** Only the 12 `PRSA_Data_*.csv` files.

```bash
aws s3 cp ../raw/beijing_air_quality/ \
  s3://csci273-abarca-cano-finalproject-source/raw/beijing_air_quality/ \
  --recursive --exclude "*" --include "PRSA_Data_*.csv"
aws s3 ls s3://csci273-abarca-cano-finalproject-source/raw/beijing_air_quality/
```

**3. Run.** Use a new run ID every time; an existing run folder is refused.

```bash
python cleaning.py --full-pipeline \
  --source s3a://csci273-abarca-cano-finalproject-source/raw/beijing_air_quality/ \
  --destination s3a://csci273-abarca-cano-finalproject-destination/runs/ \
  --run-id s3-001 2>&1 | tee run-s3-001.log
```

The same arguments work with `spark-submit --packages org.apache.hadoop:hadoop-aws:3.3.4 cleaning.py ...` on EC2.

**4. Evidence.** List the S3 keys (zero-padded partitions) and export samples and reports for the submission.

```bash
aws s3 ls s3://csci273-abarca-cano-finalproject-destination/runs/s3-001/ --recursive > s3-001-listing.txt
python export_samples.py --run s3a://csci273-abarca-cano-finalproject-destination/runs/s3-001 --out evidence/s3-001
```

A run is complete only when `RUN_COMPLETE.json` exists. If a run fails, its partial folder stays; start again with a new run ID.

**Assessed run `s3-001` (2026-12-04).** Laptop (Apple silicon, 4 GB driver) reading from and writing to the Tokyo buckets through S3A. 420,768 input rows, 420,768 valid, 0 rejected. Read-back: cleaned 420,768, aggregates 17,532, processed 17,532, predictions 3,411 rows, all schemas matching and partition names zero-padded. 4,696 S3 objects, `RUN_COMPLETE.json` written, runtime 8,005 s (about 2 h 13 min). Metrics are the same as the local and emulator runs. Evidence (credentials redacted; none appear) in `evidence/`:

| File | Contents |
| --- | --- |
| `evidence/run-s3-001.log` | full console log with counts, read-back checks and runtime |
| `evidence/s3-001-listing.txt` | `aws s3 ls --recursive` of the run folder (actual zero-padded keys) |
| `evidence/s3-001/*_sample.csv` | aggregate, processed and prediction samples read back from S3 |
| `evidence/s3-001/*.json`, `aggregation_plan.txt` | metrics, data-quality report, `explain("formatted")`, completion marker |

Almost all of the runtime is the save step. About 4,700 small partition files go from a laptop to Tokyo, and Hadoop's default output committer "renames" each file on S3 by copying and deleting it. Steps 1 to 5 take about 2 minutes.

No `TEAM/` prefix is used: no buckets were supplied, so we created our own and they hold only this project.

### S3A connector configuration

Set by `build_spark(s3=True)` in `cleaning.py` whenever the source or destination starts with `s3a://`:

| Setting | Value |
| --- | --- |
| `spark.jars.packages` | `org.apache.hadoop:hadoop-aws:3.3.4` (matches Hadoop 3.3.4 in PySpark 3.5.2; pulls aws-java-sdk-bundle 1.12.262) |
| `fs.s3a.impl` | `org.apache.hadoop.fs.s3a.S3AFileSystem` |
| `fs.s3a.aws.credentials.provider` | `com.amazonaws.auth.DefaultAWSCredentialsProviderChain` (env vars incl. session token, AWS profile, or EC2 instance role) |
| `fs.s3a.endpoint.region` | from `AWS_REGION` |
| `spark.driver.memory` | `4g` (override with `SPARK_DRIVER_MEMORY`) |

`reports/data_quality.json` records the S3A settings and the versions actually used.

## Test S3 locally with AWS Emulator (optional)

Before touching real AWS, the full S3-to-S3 run was tested against [AWS Emulator](https://github.com/aws/aws-emulator) in Docker (run `emu-003`: same counts and metrics as the local run, 4,696 objects written, all partitions zero-padded).

```bash
# Build once (Apple silicon: aarch64 package; x86: x86_64). See the AWS Emulator Docker guide.
docker build -t aws-emulator <folder with the emulator Dockerfile>
mkdir -p ~/.aws/emulator
docker run --rm --memory=2g --memory-swap=2g -p 127.0.0.1:9297:9297 \
  -e HOME="$HOME" -v "$HOME/.aws/emulator:$HOME/.aws/emulator" aws-emulator -p 9297 --telemetry off
```

In another terminal (cache the hadoop-aws jars once with a normal run first, because the emulator truststore replaces Java's default CAs):

```bash
. scripts/emulator-env.sh
aws s3 mb s3://csci273-abarca-cano-finalproject-source
aws s3 mb s3://csci273-abarca-cano-finalproject-destination
aws s3 cp ../raw/beijing_air_quality/ s3://csci273-abarca-cano-finalproject-source/raw/beijing_air_quality/ \
  --recursive --exclude "*" --include "PRSA_Data_*.csv"
python cleaning.py --full-pipeline \
  --source s3a://csci273-abarca-cano-finalproject-source/raw/beijing_air_quality/ \
  --destination s3a://csci273-abarca-cano-finalproject-destination/runs/ --run-id emu-001
```

## Run on local files (development)

```bash
python cleaning.py                                    # inspect the data: prints sections [1]-[8], saves nothing
python cleaning.py --full-pipeline --run-id local-001 # full run, saved to out/runs/local-001/ (~2 min)
python view_results.py                                # summary of the latest saved local run
```

The data folder defaults to `../raw/beijing_air_quality` (same layout as the S3 source prefix); pass `--source` to change it. Optional settings: `--min-daily-hours` (default 18), `--min-group-days` (default 10) and `--threshold` (default 75 µg/m³).

## Files

| File | What it does |
| --- | --- |
| `cleaning.py` | Entry point. Reads and validates the CSVs, runs every stage, writes and reads back the outputs. S3A settings. |
| `daily_features.py` | Daily station summaries, next-day labels and the train/validation/test split |
| `preprocessing.py` | `DailyImputer`: custom (station + month mean) and baseline (global mean) imputers, as pyspark.ml stages |
| `model.py` | Classifier pipeline, validation-based model selection, custom vs baseline comparison, majority baseline |
| `eda.py` | Missingness, gap and suspicious-value reports |
| `export_samples.py` | Copies small CSV samples and the reports of a finished run for the submission |
| `view_results.py` | Prints a summary of the latest saved local run |
| `print_versions.py` | Prints the Python, Java, Spark and Hadoop versions |
| `scripts/emulator-env.sh` | Points the AWS CLI and Spark at a local AWS Emulator (testing only) |
| `tests/` | 16 small, hand-computable correctness tests |

## Outputs

```text
runs/RUN_ID/
  cleaned/year=YYYY/month=MM/day=DD/      valid hourly rows (original measurements)
  aggregates/year=YYYY/month=MM/day=DD/   daily summaries of observed values with observed counts
  processed/year=YYYY/month=MM/day=DD/    daily features, original + custom + baseline filled, labels, split
  predictions/year=YYYY/month=MM/day=DD/  test-split predictions (custom, baseline, majority) with station/date ids
  rejected/                               rejected lines with reasons
  reports/data_quality.json               counts, missingness before/after imputation, splits, read-back, versions
  reports/metrics.json                    model selection, custom vs baseline test metrics, majority baseline
  reports/aggregation_plan.txt            explain("formatted") of the daily aggregation
  reports/cleaning_quality.json, reports/eda/*.json
  RUN_STARTED, RUN_COMPLETE.json
```

## Model and results

Unit: one station-day. Features come from the feature day (`event_date`); the label is the next calendar day's observed mean PM2.5 > 75 µg/m³ (`target_date`, at least 18 observed hours). Only `label_status = 'eligible'` rows are used.

Pipeline: `StringIndexer` + `OneHotEncoder` (station, filled wind direction) → `VectorAssembler` → `StandardScaler` (numeric) → classifier, all fitted on training rows only. Candidates (logistic regression with three L2 strengths, random forest with depth 5 and 8) were compared on validation weighted F1 using the custom-imputer features; the winner, **random forest, 100 trees, depth 8**, was refitted on train with each imputer's features and scored on the test split once.

| Test split (3,411 station-days) | Accuracy | Weighted F1 | High-day precision | High-day recall |
| --- | --- | --- | --- | --- |
| Custom imputer (station + month mean) | 0.730 | 0.730 | 0.650 | 0.653 |
| Baseline imputer (global mean) | 0.727 | 0.727 | 0.645 | 0.650 |
| Majority class (always "not high") | 0.614 | 0.467 | 0.000 | 0.000 |

Split dates: train 2013-03-01 to 2015-07-25, validation to 2016-05-12, test to 2017-02-28. The cleaning rules, timestamp policy, imputer design and limitations are explained in the report, `[Final Report] Abarca-Cano_CSCI 273.docx`.

## Data source

Chen, S. (2017). Beijing Multi-Site Air Quality [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5RK5G (CC BY 4.0).

Download from https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data, extract `PRSA2017_Data_20130301-20170228.zip`, and keep only the 12 `PRSA_Data_*.csv` files in `../raw/beijing_air_quality/`. Data and outputs stay out of Git.
