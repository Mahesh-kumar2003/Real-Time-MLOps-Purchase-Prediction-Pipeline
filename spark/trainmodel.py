from pyspark.sql import SparkSession
from pyspark.ml.feature import VectorAssembler
from pyspark.ml.classification import (
    RandomForestClassifier,
    GBTClassifier,
    LogisticRegression,
    DecisionTreeClassifier
)
from pyspark.ml.evaluation import MulticlassClassificationEvaluator
from sklearn.ensemble import RandomForestClassifier as SklearnRF, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression as SklearnLR
from sklearn.tree import DecisionTreeClassifier as SklearnDT
from sklearn.metrics import accuracy_score
import numpy as np
import mlflow
import mlflow.spark
import joblib
import os
import json
import boto3

# =========================================================
# CREATE SPARK SESSION
# =========================================================
spark = SparkSession.builder \
    .appName("ModelTrainingPipeline") \
    .getOrCreate()
print("Spark Session Started")

# =========================================================
# READ FEATURE ENGINEERED DATA FROM S3
# =========================================================
df = spark.read.json("s3a://mlops-ecommerce-project/feature-data/")
print("Feature Engineered Dataset Loaded")
df.show(5)

# =========================================================
# CREATE TARGET COLUMN
# =========================================================
print("UnitPrice Statistics:")
df.select("UnitPrice").describe().show()

high_value = df.filter(df.UnitPrice > 1000).count()
normal     = df.filter(df.UnitPrice <= 1000).count()
print(f"High value (>1000): {high_value}")
print(f"Normal (<=1000): {normal}")
print(f"Ratio: {high_value/(high_value+normal)*100:.4f}%")

df = df.withColumn("label", (df.UnitPrice > 10).cast("integer"))

print("New Label Distribution:")
df.groupBy("label").count().show()

# =========================================================
# FEATURE VECTOR
# =========================================================
assembler = VectorAssembler(
    inputCols=["Quantity", "UnitPrice", "purchase_hour", "CountryIndex"],
    outputCol="features"
)
df       = assembler.transform(df)
final_df = df.select("features", "label")
print("Final ML Dataset Ready")
final_df.show(5, truncate=False)

# =========================================================
# TRAIN TEST SPLIT
# =========================================================
train_data, test_data = final_df.randomSplit([0.8, 0.2], seed=42)
print("Training Records:", train_data.count())
print("Testing Records:",  test_data.count())

# =========================================================
# DEFINE ALL SPARK MODELS
# =========================================================
models = {
    "RandomForest": RandomForestClassifier(
        labelCol="label", featuresCol="features", numTrees=20, maxDepth=5
    ),
    "DecisionTree": DecisionTreeClassifier(
        labelCol="label", featuresCol="features", maxDepth=5
    ),
    "LogisticRegression": LogisticRegression(
        labelCol="label", featuresCol="features", maxIter=10
    ),
    "GradientBoosting": GBTClassifier(
        labelCol="label", featuresCol="features", maxIter=10, maxDepth=5
    )
}

# =========================================================
# EVALUATOR FUNCTION
# =========================================================
def evaluate_model(predictions):
    results = {}
    for metric_name, metric in [
        ("accuracy",  "accuracy"),
        ("f1_score",  "f1"),
        ("precision", "weightedPrecision"),
        ("recall",    "weightedRecall")
    ]:
        evaluator = MulticlassClassificationEvaluator(
            labelCol="label", predictionCol="prediction", metricName=metric
        )
        results[metric_name] = evaluator.evaluate(predictions)
    return results

# =========================================================
# MLFLOW EXPERIMENT
# =========================================================
mlflow.set_experiment("ecommerce-purchase-prediction")

best_model      = None
best_accuracy   = 0
best_model_name = ""
all_results     = {}
trained_models  = {}

# =========================================================
# TRAIN ALL 4 SPARK MODELS
# =========================================================
for model_name, model in models.items():
    print(f"\n{'='*50}")
    print(f"Training: {model_name}")
    print(f"{'='*50}")

    with mlflow.start_run(run_name=model_name):
        mlflow.log_param("model_type",  model_name)
        mlflow.log_param("train_split", "80%")
        mlflow.log_param("test_split",  "20%")

        if model_name == "RandomForest":
            mlflow.log_param("num_trees", 20)
            mlflow.log_param("max_depth", 5)
        elif model_name == "GradientBoosting":
            mlflow.log_param("max_iter",  10)
            mlflow.log_param("max_depth", 5)
        elif model_name == "LogisticRegression":
            mlflow.log_param("max_iter", 10)
        elif model_name == "DecisionTree":
            mlflow.log_param("max_depth", 5)

        trained     = model.fit(train_data)
        predictions = trained.transform(test_data)

        print(f"\n--- {model_name} Predictions (sample) ---")
        predictions.select("features", "label", "prediction").show(10, truncate=False)

        print(f"--- {model_name} Prediction Distribution ---")
        predictions.groupBy("prediction").count().show()

        correct = predictions.filter(predictions.label == predictions.prediction).count()
        wrong   = predictions.filter(predictions.label != predictions.prediction).count()
        total   = correct + wrong
        print(f"Correct: {correct}/{total}  |  Wrong: {wrong}/{total}")

        metrics = evaluate_model(predictions)
        print(f"Accuracy: {metrics['accuracy']:.6f} | F1: {metrics['f1_score']:.6f}")

        mlflow.log_metric("accuracy",  metrics["accuracy"])
        mlflow.log_metric("f1_score",  metrics["f1_score"])
        mlflow.log_metric("precision", metrics["precision"])
        mlflow.log_metric("recall",    metrics["recall"])
        print(f"Logged to MLflow ")

        all_results[model_name]    = metrics
        trained_models[model_name] = trained

        if metrics["accuracy"] > best_accuracy:
            best_accuracy   = metrics["accuracy"]
            best_model      = trained
            best_model_name = model_name

# =========================================================
# PRINT FINAL COMPARISON
# =========================================================
print(f"\n{'='*60}")
print("FINAL MODEL COMPARISON")
print(f"{'='*60}")
print(f"{'Model':<25} {'Accuracy':<12} {'F1':<12} {'Precision':<12} {'Recall'}")
print("-" * 60)
for name, metrics in all_results.items():
    marker = " ← BEST" if name == best_model_name else ""
    print(f"{name:<25} {metrics['accuracy']:<12.6f} {metrics['f1_score']:<12.6f} {metrics['precision']:<12.6f} {metrics['recall']:.6f}{marker}")

print(f"\nBest Model   : {best_model_name}")
print(f"Best Accuracy: {best_accuracy:.6f}")

# =========================================================
# SAVE SPARK BEST MODEL TO S3 (Spark native format)
# =========================================================
model_s3_path = "s3a://mlops-ecommerce-project/models/best_model"
best_model.write().overwrite().save(model_s3_path)
print(f"Spark best model saved to S3: {model_s3_path}")

# =========================================================
# S3 CLIENT
# =========================================================
s3 = boto3.client(
    's3',
    aws_access_key_id=os.getenv('AWS_ACCESS_KEY'),
    aws_secret_access_key=os.getenv('AWS_SECRET_KEY'),
    region_name=os.getenv('AWS_REGION', 'ap-south-1')
)

# =========================================================
# SAVE SUMMARY JSON TO S3
# =========================================================
summary = {
    "best_model":    best_model_name,
    "best_accuracy": best_accuracy,
    "all_results":   all_results
}
s3.put_object(
    Bucket='mlops-ecommerce-project',
    Key='models/summary.json',
    Body=json.dumps(summary, indent=4)
)
print("Summary JSON saved to S3")

# =========================================================
# CONVERT TO PANDAS — Spark session still alive here 
# =========================================================
print(f"\nConverting data to Pandas for sklearn re-training...")
pandas_train = train_data.toPandas()
pandas_test  = test_data.toPandas()

X_train = np.array(pandas_train["features"].apply(lambda x: x.toArray()).tolist())
y_train = pandas_train["label"].values
X_test  = np.array(pandas_test["features"].apply(lambda x: x.toArray()).tolist())
y_test  = pandas_test["label"].values
print(f"Train: {X_train.shape} | Test: {X_test.shape}")

# =========================================================
# TRAIN ONLY THE WINNING ALGORITHM IN SKLEARN
# =========================================================
sklearn_model_map = {
    "RandomForest":       SklearnRF(n_estimators=20, max_depth=5, random_state=42),
    "GradientBoosting":   GradientBoostingClassifier(n_estimators=10, max_depth=5, random_state=42),
    "LogisticRegression": SklearnLR(max_iter=10),
    "DecisionTree":       SklearnDT(max_depth=5, random_state=42),
}

print(f"Re-training winner ({best_model_name}) in sklearn...")
sklearn_clf = sklearn_model_map[best_model_name]   # only the winner
sklearn_clf.fit(X_train, y_train)                  # train on same data

sklearn_acc = accuracy_score(y_test, sklearn_clf.predict(X_test))
print(f"Spark  {best_model_name} accuracy : {best_accuracy:.6f}")
print(f"sklearn {best_model_name} accuracy: {sklearn_acc:.6f}")

# =========================================================
# SAVE SKLEARN .pkl TO S3 — this is what the API uses
# =========================================================
local_pkl = "/tmp/model.pkl"
joblib.dump(sklearn_clf, local_pkl)

s3.upload_file(
    Filename=local_pkl,
    Bucket="mlops-ecommerce-project",
    Key="models/sklearn/model.pkl"
)
print("sklearn model.pkl uploaded to S3")

model_info = {
    "model_name":       best_model_name,
    "sklearn_accuracy": sklearn_acc,
    "spark_accuracy":   best_accuracy,
    "feature_order":    ["Quantity", "UnitPrice", "purchase_hour", "CountryIndex"]
}
s3.put_object(
    Bucket="mlops-ecommerce-project",
    Key="models/sklearn/model_info.json",
    Body=json.dumps(model_info, indent=4)
)
print("model_info.json saved to S3")

# =========================================================
# STOP SPARK SESSION — always last 
# =========================================================
spark.stop()
print("Spark Session Stopped")
