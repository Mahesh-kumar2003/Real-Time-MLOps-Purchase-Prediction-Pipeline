FROM apache/spark:3.5.0
WORKDIR /app
COPY . .
USER root
RUN pip install boto3 mlflow scikit-learn pandas joblib
CMD ["/opt/spark/bin/spark-submit", "preprocessing.py"]
