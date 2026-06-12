from kafka import KafkaProducer
import pandas as pd
import json
import time

producer = KafkaProducer(
    bootstrap_servers='kafka:9092',
    value_serializer=lambda v: json.dumps(v).encode('utf-8')
)
print("Kafka Producer Connected")

df = pd.read_csv('/data/online_retail.csv', encoding='latin-1')
print(f"CSV Loaded Successfully - Total Rows: {len(df)}")

for index, row in df.iterrows():
    event = {
        "InvoiceNo": str(row['InvoiceNo']),
        "StockCode": str(row['StockCode']),
        "Description": str(row['Description']),
        "Quantity": int(row['Quantity']),
        "InvoiceDate": str(row['InvoiceDate']),
        "UnitPrice": float(row['UnitPrice']),
        "CustomerID": str(row['CustomerID']),
        "Country": str(row['Country'])
    }
    producer.send('purchase-events', event)

    # ✅ Print every 1000 rows instead of every row
    if index % 1000 == 0:
        print(f"Events Sent: {index}/{len(df)}")

    # ✅ No sleep OR very small delay
    time.sleep(0)   # 0.01s per row = 500,000 rows = ~83 minutes

producer.flush()
print("All Events Sent Successfully")
