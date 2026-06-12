from pyspark.sql import SparkSession
from pyspark.sql.functions import col

# Create Spark Session
spark = SparkSession.builder \
    .appName("Preprocessing") \
    .getOrCreate()

print("Spark Session Started")

# Read JSON files from S3
df = spark.read.json("s3a://mlops-ecommerce-project/raw-data/*.json")

print("Raw Data")
df.show()

# Remove null CustomerID
df = df.filter(col("CustomerID").isNotNull())

# Remove invalid Quantity
df = df.filter(col("Quantity") > 0)

# Remove invalid price
df = df.filter(col("UnitPrice") > 0)

# Remove duplicates
df = df.dropDuplicates()

print("Cleaned Data")
df.show()

# Save cleaned data
df.write.mode("overwrite").json(
    "s3a://mlops-ecommerce-project/cleaned-data/"
)

print("Cleaned Data Saved")