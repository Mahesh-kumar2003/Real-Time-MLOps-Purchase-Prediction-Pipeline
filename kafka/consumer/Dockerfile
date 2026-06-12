FROM python:3.10

WORKDIR /app

COPY . .

RUN pip install kafka-python boto3 python-dotenv

CMD ["python", "consumer.py"]
