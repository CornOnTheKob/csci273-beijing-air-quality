import csv
import datetime as dt
import math

import pytest
from pyspark.ml import Pipeline
from pyspark.sql import functions as F

from cleaning import RAW_COLUMNS, NUMERIC_COLUMNS, clean, coverage, missing_summary, read_raw, reserve_run, write_table
from daily_features import build_daily, label_daily
from preprocessing import DailyImputer

STATION = "Aotizhongxin"


def raw_row(no, hour, **changes):
    row = dict(zip(RAW_COLUMNS, [str(no),"2014","1","9",str(hour),"10","20","3","40","500","60",
                                "-1.5","1020","-10","0","N","2",STATION]))
    row.update(changes)
    return [row[c] for c in RAW_COLUMNS]


@pytest.fixture(scope="module")
def cleaned(spark, tmp_path_factory):
    folder = tmp_path_factory.mktemp("station-input")
    path = folder/f"PRSA_Data_{STATION}_20130301-20170228.csv"
    records = [raw_row(1,0), raw_row(2,0),  # identical measurements: keep source line 2
               raw_row(3,1), raw_row(3,1, **{"PM2.5":"99"}),  # conflicting copies: both rejected
               raw_row(5,2, **{"PM2.5":"Infinity", "wd":" n "}),
               raw_row(6,3, PM10="-1", CO="NaN", TEMP='bad,"quoted"'),
               raw_row(7,4, year="2014.9"), raw_row(8,5,month="2",day="30"),
               raw_row(9,24), raw_row(10,6,station="Typo"), raw_row(11,7,station="Dongsi"),
               raw_row(12,8)+[""], raw_row("1.5",9), raw_row(14,10, DEWP="10")]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(RAW_COLUMNS)
        writer.writerows(records)
    (folder/"data.csv").write_text("irrelevant,stock,file\n")
    raw = read_raw(spark, str(folder), [STATION]).cache()
    result = clean(raw)
    result.valid.cache()
    result.rejected.cache()
    yield raw, result, folder
    raw.unpersist()
    result.valid.unpersist()
    result.rejected.unpersist()


def test_reconciliation_and_conflicts(cleaned):
    raw, result, _ = cleaned
    assert (raw.count(), result.valid.count(), result.rejected.count()) == (14,4,10)
    reasons = {r.reject_reason:r['count'] for r in result.rejected.groupBy("reject_reason").count().collect()}
    assert reasons == {"duplicate_identical":1, "conflicting_station_hour":2, "invalid_time_integer":1,
                       "invalid_date":1,"invalid_hour":1,"unknown_station":1,"station_filename_mismatch":1,
                       "malformed_csv":1,"invalid_row_number":1}
    assert result.valid.filter("hour = 0").first().source_row_no == 1  # keep the first identical copy
    assert result.valid.filter("hour = 1").count() == 0
    assert result.rejected.filter("reject_reason = 'conflicting_station_hour'").select("pm25").distinct().count() == 2
    malformed = result.rejected.filter("reject_reason = 'malformed_csv'").first()
    assert malformed.raw_record.endswith(",")  # the original line is kept for checking


def test_measurement_rules_preserve_legitimate_values(cleaned):
    _, result, _ = cleaned
    row = result.valid.filter("hour = 2").first()
    assert row.pm25 is None and row.pm25_issue == "non_finite"
    assert row.temp == -1.5 and row.rain == 0 and row.wd == "N"
    row = result.valid.filter("hour = 3").first()
    assert row.pm10 is None and row.pm10_issue == "out_of_domain"
    assert row.co is None and row.co_issue == "non_finite"
    assert row.temp is None and row.temp_issue == "unparseable"
    assert result.valid.filter("hour = 10").first().flag_dewp_gt_temp is True


def test_absent_station_and_empty_summary(cleaned):
    _, result, _ = cleaned
    rows = {r.station:r.hours for r in coverage(result.valid,[STATION,"Dongsi"]).collect()}
    assert rows == {STATION:4, "Dongsi":0}
    assert missing_summary(result.valid.limit(0),["pm25"]) == {"pm25":{"missing":0,"rate":None}}


def test_file_manifest_and_header(spark, cleaned, tmp_path):
    _, _, folder = cleaned
    with pytest.raises(ValueError, match="manifest"):
        read_raw(spark,str(folder))
    (tmp_path/f"PRSA_Data_{STATION}_20130301-20170228.csv").write_text("wrong,header\n")
    with pytest.raises(ValueError, match="header"):
        read_raw(spark,str(tmp_path),[STATION])


def test_local_dates_survive_timezone_changes(spark, cleaned):
    raw, _, _ = cleaned
    old = spark.conf.get("spark.sql.session.timeZone")
    try:
        for zone in ["UTC","America/Los_Angeles","Asia/Shanghai"]:
            spark.conf.set("spark.sql.session.timeZone",zone)
            row = clean(raw).valid.filter("hour = 0").select("event_date","event_ts").first()
            assert row.event_date == dt.date(2014,1,9)
            assert row.event_ts == dt.datetime(2014,1,9)
    finally:
        spark.conf.set("spark.sql.session.timeZone",old)


def test_daily_hand_calculation_and_incomplete_rain(spark):
    rows=[]
    for hour in range(24):
        values = {c:float(hour) for c in NUMERIC_COLUMNS.values()}
        values.update(pm25=10.0 if hour==0 else 20.0 if hour==1 else None,
                      rain=None if hour==23 else 0.0)
        rows.append((STATION,dt.date(2014,1,9),*values.values(),"N" if hour%2==0 else "S"))
    schema = "station string, event_date date, " + ", ".join(c+" double" for c in NUMERIC_COLUMNS.values()) + ", wd string"
    hourly = spark.createDataFrame(rows,schema)
    row=build_daily(hourly,min_hours=2).first()
    assert row.row_count==24 and row.pm25_observed_count==2
    assert row.pm25_mean_observed==15 and row.pm25_mean==15
    assert row.pm25_coverage==2/24 and row.pm25_max_observed==20
    assert row.rain_sum_observed==0 and row.rain_total is None
    assert row.wd_mode == "N"  # deterministic alphabetical tie
    assert build_daily(hourly,min_hours=18).first().pm25_mean is None


def test_labels_require_exact_next_day_coverage_and_same_split(spark):
    records=[("2015-07-24",50.0,24),("2015-07-25",75.0,24),("2015-07-26",90.0,24),
             ("2015-07-27",100.0,1),("2014-01-01",50.0,24),("2014-01-03",90.0,24)]
    daily=spark.createDataFrame([(STATION,dt.date.fromisoformat(d),v,n) for d,v,n in records],
                                "station string, event_date date, pm25_mean_observed double, pm25_observed_count long")
    rows={str(r.event_date):r for r in label_daily(daily).collect()}
    assert rows['2015-07-24'].label==0  # threshold is strictly greater than 75
    assert rows['2015-07-25'].label is None and rows['2015-07-25'].label_status=='crosses_split_boundary'
    assert rows['2015-07-26'].label is None and rows['2015-07-26'].label_status=='insufficient_target_coverage'
    assert rows['2014-01-01'].label_status=='missing_next_day'  # do not shift to Jan 3


def test_imputer_fallbacks_and_leakage(spark):
    schema="station string, calendar_month int, x double, empty double, wd_mode string, split string, label double"
    train=spark.createDataFrame([("A",1,10.0,None,"N","train",0.0),("A",1,30.0,None,"S","train",1.0),
                                 ("B",1,100.0,None,"N","train",1.0),("A",2,None,None,None,"train",0.0)],schema)
    future=spark.createDataFrame([("A",1,None,None,None,"test",None),("B",1,None,None,None,"test",1.0),
                                  ("C",1,None,None,None,"test",0.0),(None,None,None,None,None,"test",None),
                                  ("A",1,999.0,None,"W","test",1.0)],schema)
    model=Pipeline(stages=[DailyImputer(["x","empty"],min_group_days=2)]).fit(train)
    rows=model.transform(future).collect()
    assert model.stages[0].dropped == ["empty"]
    a=next(r for r in rows if r.station=='A' and r.x is None)
    assert a.x_filled==20 and a.x_filled_source=='station_month' and a.label is None and a.x is None
    assert a.wd_mode_filled=='N'
    for r in rows:
        if r.station!='A':
            assert math.isclose(r.x_filled,140/3) and r.x_filled_source=='global'
    assert next(r for r in rows if r.x==999).x_filled==999
    baseline=Pipeline(stages=[DailyImputer(["x"],strategy='global')]).fit(train)
    assert all(math.isclose(r.x_filled,140/3) for r in baseline.transform(future).filter('x is null').collect())
    with pytest.raises(ValueError, match="training rows only"):
        DailyImputer(["x"]).fit(train.unionByName(future))


def test_partition_readback_and_run_protection(spark,tmp_path):
    df=spark.createDataFrame([(dt.date(2014,1,9),1.0),(dt.date(2014,2,10),2.0)],"event_date date, value double")
    run=reserve_run(spark,str(tmp_path),'test-run')
    with pytest.raises(FileExistsError):
        reserve_run(spark,str(tmp_path),'test-run')
    report=write_table(df,run+'/aggregates')
    assert report['rows']==2 and report['schema_matches'] and report['partition_names_checked']
    assert (tmp_path/'test-run/aggregates/year=2014/month=01/day=09').is_dir()
    with pytest.raises(ValueError):
        reserve_run(spark,str(tmp_path),'../unsafe')
    with pytest.raises(ValueError,match='Null event dates'):
        write_table(spark.createDataFrame([(None,)],'event_date date'),run+'/invalid')


def test_reader_full_station_size(spark,tmp_path):
    path=tmp_path/f"PRSA_Data_{STATION}_20130301-20170228.csv"
    with path.open('w',newline='') as f:
        writer=csv.writer(f)
        writer.writerow(RAW_COLUMNS)
        writer.writerows(raw_row(i+1,i%24) for i in range(35064))
    raw=read_raw(spark,str(tmp_path),[STATION])
    try:
        assert raw.count()==35064
        assert raw.agg(F.max(F.col('No').cast('int'))).first()[0]==35064
        assert raw.filter('structural_error').count()==0
    finally:
        raw.unpersist()


def test_other_pyspark_version_warns_instead_of_stopping(monkeypatch):
    import cleaning
    monkeypatch.setattr(cleaning.pyspark,'__version__','3.5.3')
    with pytest.warns(UserWarning,match='Expected PySpark 3.5.2'):
        assert cleaning.check_pyspark_version() is False
