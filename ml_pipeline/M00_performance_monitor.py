import argparse
import os
import glob
import pandas as pd
import pickle
from datetime import datetime, timedelta
from dateutil.relativedelta import relativedelta
import pprint
import pyspark
import pyspark.sql.functions as F
from pyspark.sql.functions import col, to_date
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

# --------------------------------
# Parse Command Line Arguments
# --------------------------------
parser = argparse.ArgumentParser(description="Model Performance Monitoring Script")
parser.add_argument('--snapshotdate', type=str, help='Runtime date YYYY-MM-DD')
args = parser.parse_args()

# Normalize snapshot date to 1st of month
current_date = datetime.strptime(args.snapshotdate, "%Y-%m-%d").date().replace(day=1)
current_date_str = current_date.strftime("%Y-%m-%d")

# Initialize SparkSession
spark = pyspark.sql.SparkSession.builder \
    .appName("monitor") \
    .master("local[*]") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# --- CONFIG ---
config = {}
config["snapshot_date"] = current_date
config["snapshot_date_str"] = current_date_str

# Model = snapshot_date - 1 month
config["model_date"] = (current_date - relativedelta(months=1)).replace(day=1)
config["model_date_str"] = config["model_date"].strftime("%Y-%m-%d")
config["model_name"] = f"credit_model_{config['model_date_str'].replace('-', '_')}.pkl"

config["model_predictions_root"] = "../datamart/gold/model_predictions/"

pprint.pprint(config)

# --------------------------------
# STEP 1: Resolve the correct prediction directory
# --------------------------------
expected_pred_dir = os.path.join(
    config["model_predictions_root"],
    config["model_name"][:-4] + "/"
)

if os.path.exists(expected_pred_dir):
    pred_dir = expected_pred_dir
    print(f">>> Using expected prediction directory: {pred_dir}")
else:
    print(f"WARNING: Prediction directory not found: {expected_pred_dir}")
    print("Searching for latest available prediction directory...")

    all_dirs = sorted(
        d for d in os.listdir(config["model_predictions_root"])
        if os.path.isdir(os.path.join(config["model_predictions_root"], d))
    )

    if not all_dirs:
        raise FileNotFoundError("No model_predictions directory found at all!")

    latest_dir = all_dirs[-1]
    pred_dir = os.path.join(config["model_predictions_root"], latest_dir)
    print(f">>> Fallback to latest available prediction directory: {pred_dir}")

# Load prediction files
pred_files = sorted(glob.glob(os.path.join(pred_dir, "*.parquet")))
if not pred_files:
    raise FileNotFoundError(f"No prediction files found in {pred_dir}")

prediction_sdf = spark.read.parquet(*pred_files)
prediction_sdf = prediction_sdf.withColumn("snapshot_date", to_date(col("snapshot_date")))
prediction_sdf = prediction_sdf.withColumn(
    "predicted_label", F.when(col("model_predictions") >= 0.5, 1).otherwise(0)
)

# Fallback prediction date
available_pred_dates = (
    prediction_sdf.select("snapshot_date").distinct().toPandas()["snapshot_date"].tolist()
)

if config["snapshot_date"] not in available_pred_dates:
    last_available = max(available_pred_dates)
    print(f"WARNING: No prediction for {config['snapshot_date']}. Using last available: {last_available}")
    config["snapshot_date"] = last_available
    config["snapshot_date_str"] = last_available.strftime("%Y-%m-%d")

prediction_sdf = prediction_sdf.filter(col("snapshot_date") == config["snapshot_date"])
print(">>> Using prediction snapshot:", config["snapshot_date"])

# --------------------------------
# STEP 2: Load Label Store
# --------------------------------
label_dir = "../datamart/gold/label_store/"
label_files = sorted(glob.glob(os.path.join(label_dir, "*.parquet")))

if not label_files:
    raise FileNotFoundError("No label files found in label_store!")

label_sdf = spark.read.parquet(*label_files)
label_sdf = label_sdf.withColumn("snapshot_date", to_date(col("snapshot_date")))

available_label_dates = (
    label_sdf.select("snapshot_date").distinct().toPandas()["snapshot_date"].tolist()
)

if config["snapshot_date"] not in available_label_dates:
    last_label = max(available_label_dates)
    print(f"WARNING: No label for {config['snapshot_date']}. Using last available: {last_label}")
    config["snapshot_date"] = last_label
    config["snapshot_date_str"] = last_label.strftime("%Y-%m-%d")

label_sdf = label_sdf.filter(col("snapshot_date") == config["snapshot_date"])
print(">>> Using label snapshot:", config["snapshot_date"])

# --------------------------------
# STEP 3: Join + Evaluate
# --------------------------------
monitor_sdf = label_sdf.join(prediction_sdf, on=["Customer_ID"], how="left")
monitor_pdf = monitor_sdf.toPandas()

y_true = monitor_pdf["label"]
y_prob = monitor_pdf["model_predictions"]
y_pred = monitor_pdf["predicted_label"]

accuracy = accuracy_score(y_true, y_pred)
f1 = f1_score(y_true, y_pred)
auc = roc_auc_score(y_true, y_prob)

print(">>> Metrics")
print("Accuracy:", accuracy)
print("F1:", f1)
print("AUC:", auc)

# --------------------------------
# STEP 4: Save results
# --------------------------------
monitor_output_dir = "../datamart/gold/model_monitor/performance/"
os.makedirs(monitor_output_dir, exist_ok=True)

out_pdf = pd.DataFrame([{
    "model_name": config["model_name"],
    "prediction_dir": pred_dir,
    "snapshot_date": config["snapshot_date_str"],
    "accuracy": accuracy,
    "f1": f1,
    "auc": auc
}])

output_path = os.path.join(
    monitor_output_dir,
    f"monitor_performance_{config['snapshot_date_str'].replace('-', '_')}.parquet"
)

spark.createDataFrame(out_pdf).write.mode("overwrite").parquet(output_path)
print(">>> Saved monitoring result to:", output_path)

spark.stop()
