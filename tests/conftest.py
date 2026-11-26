import pytest
from cleaning import build_spark


@pytest.fixture(scope="session")
def spark():
    session = build_spark("local[2]")
    session.conf.set("spark.sql.shuffle.partitions", "2")
    session.sparkContext.setLogLevel("ERROR")
    yield session
    session.stop()
