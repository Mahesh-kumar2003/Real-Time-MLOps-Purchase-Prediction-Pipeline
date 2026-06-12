from pyspark.sql import SparkSession
from pyspark.sql.functions import hour, to_timestamp, col
from pyspark.ml.feature import StringIndexer

spark = SparkSession.builder \
    .appName("FeatureEngineering") \
    .getOrCreate()

df = spark.read.json(
    "s3a://mlops-ecommerce-project/cleaned-data/"
)
print("Cleaned Data")
df.show()

# ✅ Correct format - matches "25-09-2011 12:02"
df = df.withColumn(
    "InvoiceDate",
    to_timestamp(col("InvoiceDate"), "dd-MM-yyyy HH:mm")
)

# ✅ Now extract hour correctly
df = df.withColumn(
    "purchase_hour",
    hour(col("InvoiceDate"))
)

# Convert Country to number
indexer = StringIndexer(
    inputCol="Country",
    outputCol="CountryIndex"
)
df = indexer.fit(df).transform(df)

print("Feature Engineered Data")
df.show()

# ✅ Verify purchase_hour exists before saving
print("Columns:", df.columns)

df.write.mode("overwrite").json(
    "s3a://mlops-ecommerce-project/feature-data/"
)
print("Feature Data Saved")
