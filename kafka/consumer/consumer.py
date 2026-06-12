from kafka import KafkaConsumer
import boto3
import json
import uuid
import os
from dotenv import load_dotenv

load_dotenv()

AWS_ACCESS_KEY = os.getenv("AWS_ACCESS_KEY")
AWS_SECRET_KEY = os.getenv("AWS_SECRET_KEY")
AWS_REGION = os.getenv("AWS_REGION")
S3_BUCKET = os.getenv("S3_BUCKET")

s3 = boto3.client(
    's3',
    aws_access_key_id=AWS_ACCESS_KEY,
    aws_secret_access_key=AWS_SECRET_KEY,
    region_name=AWS_REGION
)

consumer = KafkaConsumer(
    'purchase-events',
    bootstrap_servers='kafka:9092',
    value_deserializer=lambda x: json.loads(x.decode('utf-8')),
    auto_offset_reset='earliest',         # ✅ Read from beginning
    enable_auto_commit=True,
    group_id='retail-consumer-group'
)

print("Kafka Consumer Started...")

batch = []
BATCH_SIZE = 1000     # ✅ Upload 1000 records at once to S3

for message in consumer:
    data = message.value
    batch.append(data)

    # ✅ Upload every 1000 messages as one file
    if len(batch) >= BATCH_SIZE:
        file_name = f"raw-data/batch-{uuid.uuid4()}.json"
        s3.put_object(
            Bucket=S3_BUCKET,
            Key=file_name,
            Body=json.dumps(batch)
        )
        print(f"✅ Uploaded batch of {BATCH_SIZE} records to S3: {file_name}")
        batch = []    # Reset batch
