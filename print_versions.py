import platform
from pyspark.sql import SparkSession

spark = SparkSession.builder.appName("print_versions").getOrCreate()
spark.sparkContext.setLogLevel("ERROR")
jvm = spark.sparkContext._jvm

print("Python:", platform.python_version())
print("Java:", jvm.System.getProperty("java.version"))
print("Spark:", spark.version)

# hadoop-aws on EC2 must match this
print("Hadoop:", jvm.org.apache.hadoop.util.VersionInfo.getVersion())

spark.stop()
