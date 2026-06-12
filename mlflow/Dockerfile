FROM python:3.10

WORKDIR /mlflow

RUN pip install mlflow boto3

EXPOSE 5000

CMD ["mlflow", "server", "--host", "0.0.0.0", "--port", "5000", "--backend-store-uri", "/mlflow/experiments", "--default-artifact-root", "s3://mlops-ecommerce-project/mlflow-artifacts/", "--serve-artifacts", "--dev"]
