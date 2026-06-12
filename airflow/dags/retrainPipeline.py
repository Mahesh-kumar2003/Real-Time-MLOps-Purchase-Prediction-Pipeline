from airflow import DAG

from airflow.operators.bash import BashOperator

from datetime import datetime


default_args = {
    "owner": "mahesh",
    "start_date": datetime(2025, 1, 1)
}


dag = DAG(
    dag_id="mlops_retrain_pipeline",
    default_args=default_args,
    schedule_interval="@daily",
    catchup=False
)


# =====================================================
# PREPROCESSING TASK
# =====================================================

preprocessing_task = BashOperator(
    task_id="preprocessing_task",

    bash_command=
    "python /opt/airflow/spark/preprocessing.py",

    dag=dag
)


# =====================================================
# FEATURE ENGINEERING TASK
# =====================================================

feature_task = BashOperator(
    task_id="feature_engineering_task",

    bash_command=
    "python /opt/airflow/spark/feature_engineering.py",

    dag=dag
)


# =====================================================
# MODEL TRAINING TASK
# =====================================================

training_task = BashOperator(
    task_id="training_task",

    bash_command=
    "python /opt/airflow/spark/train_model.py",

    dag=dag
)


# =====================================================
# PIPELINE ORDER
# =====================================================

preprocessing_task >> feature_task >> training_task