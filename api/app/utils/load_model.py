import joblib
import boto3
import os

MODEL_LOCAL_PATH = "model/model.pkl"

def download_model_from_s3():
    """Download model from S3 if not already present locally."""
    if not os.path.exists(MODEL_LOCAL_PATH):
        print("Downloading model from S3...")
        os.makedirs("model", exist_ok=True)
        s3 = boto3.client(
            "s3",
            aws_access_key_id=os.getenv("AWS_ACCESS_KEY"),
            aws_secret_access_key=os.getenv("AWS_SECRET_KEY"),
            region_name=os.getenv("AWS_REGION", "ap-south-1")
        )
        s3.download_file(
            Bucket="mlops-ecommerce-project",
            Key="models/sklearn/model.pkl",
            Filename=MODEL_LOCAL_PATH
        )
        print("Model downloaded from S3 ✅")
    else:
        print("Model already exists locally, skipping download.")

# Download on import
download_model_from_s3()

# Load into memory
model = joblib.load(MODEL_LOCAL_PATH)
print("Model Loaded Successfully")
