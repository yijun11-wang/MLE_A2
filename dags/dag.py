from airflow import DAG
from airflow.operators.bash import BashOperator
from datetime import datetime

default_args = {
    'owner': 'airflow',
    'retries': 1,
}

with DAG(
    dag_id='data_ml_pipeline',
    description='ETL + ML monthly pipeline',
    schedule_interval='0 0 1 * *',  #run at every month 1st 00:00
    start_date=datetime(2024, 10, 1),
    catchup=False,
) as dag:

#data pipeline

# -- label store --

    dep_check_source_label_data = BashOperator(
        task_id='dep_check_source_label_data',
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D00_label_source_check.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )   


    bronze_label_store = BashOperator(
        task_id='bronze_label_store',
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D10_bronze_label.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )                

    silver_label_store = BashOperator(
        task_id='silver_label_store',
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D20_silver_label.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )

    gold_label_store = BashOperator(
        task_id='gold_label_store',
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D30_gold_label.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )

    label_store_completed = BashOperator(
        task_id='label_store_completed',
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D40_label_store_completed.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )

    # Define task dependencies to run scripts sequentially
    dep_check_source_label_data >> bronze_label_store >> silver_label_store >> gold_label_store >> label_store_completed


    #----- feature store ---------
    dep_check_source_data_bronze_clickstream = BashOperator(
        task_id="dep_check_source_data_bronze_clickstream",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D01_source_check_bronze_clickstream.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )

    dep_check_source_data_bronze_attributes = BashOperator(
        task_id="dep_check_source_data_bronze_attributes",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D02_source_check_bronze_attributes.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )


    dep_check_source_data_bronze_financials = BashOperator(
        task_id="dep_check_source_data_bronze_financials",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D03_source_check_bronze_financials.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )

    bronze_clickstream = BashOperator(
        task_id="bronze_clickstream",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D11_bronze_clickstream.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )
   
    bronze_attributes = BashOperator(
        task_id="bronze_attributes",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D12_bronze_attributes.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )


    bronze_financials = BashOperator(
        task_id="bronze_financials",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D13_bronze_financials.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )

    silver_clickstream = BashOperator(
        task_id="silver_clickstream",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D21_silver_clickstream.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )


    silver_attributes = BashOperator(
        task_id="silver_attributes",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D22_silver_attributes.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )


    silver_financials = BashOperator(
        task_id="silver_financials",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D23_silver_financials.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )


    gold_eng = BashOperator(
        task_id="gold_eng",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D31_gold_eng.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )


    gold_cust_fin_risk = BashOperator(
        task_id="gold_cust_fin_risk",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D32_gold_cust_fin_risk.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )

    feature_store_completed = BashOperator(
        task_id="feature_store_completed",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 data_pipeline/D41_feature_store_completed.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )
   
    # Define task dependencies to run scripts sequentially
    dep_check_source_data_bronze_clickstream >> bronze_clickstream >> silver_clickstream >> gold_eng
    dep_check_source_data_bronze_attributes >> bronze_attributes >> silver_attributes >> gold_cust_fin_risk
    dep_check_source_data_bronze_financials >> bronze_financials >> silver_financials
    gold_eng >> feature_store_completed
    gold_cust_fin_risk >> feature_store_completed

    #--------- ML pipeline ---------
    model_inference_start = BashOperator(
        task_id="model_inference_start",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 ml_pipeline/I00_inference_start.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )
    inference = BashOperator(
        task_id='inference',
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 ml_pipeline/I01_inference.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )
    model_inference_completed = BashOperator(
        task_id="model_inference_completed",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 ml_pipeline/I02_inference_completed.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )
    

    #----- model auto training ---------
    model_automl_start = BashOperator(
        task_id="model_automl_start",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 ml_pipeline/A00_automl_start.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )

    automl = BashOperator(
        task_id='automl',
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 ml_pipeline/A01_automl.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )
    model_automl_completed = BashOperator(
        task_id="model_automl_completed",
        bash_command=(
            'cd /opt/airflow/scripts && '
            'python3 ml_pipeline/A02_automl_completed.py '
            '--snapshotdate "{{ ds }}"'
        ),
    )
    # Define task dependencies to run scripts sequentially
    feature_store_completed >> model_automl_start
    label_store_completed >> model_automl_start
    model_automl_start >> automl >> model_automl_completed
    
    # Define task dependencies to run scripts sequentially
    model_automl_completed >> model_inference_start
    model_inference_start >> inference >> model_inference_completed

    #------- monitor ----------
    model_performance_monitor = BashOperator(
    task_id="model_performance_monitor",
    bash_command=(
        'cd /opt/airflow/scripts && '
        'python3 ml_pipeline/M00_performance_monitor.py '
        '--snapshotdate "{{ ds }}"'
        ),
    )

    model_stability_monitor = BashOperator(
    task_id="model_stability_monitor",
    bash_command=(
        'cd /opt/airflow/scripts && '
        'python3 ml_pipeline/M01_stability_monitor.py '
        '--snapshotdate "{{ ds }}"'
        ),
    )
    model_inference_completed >> model_performance_monitor >> model_stability_monitor
