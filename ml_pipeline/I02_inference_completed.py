import os
from datetime import datetime
from dateutil.relativedelta import relativedelta
import argparse
import pprint
import pyspark
import pyspark.sql.functions as F
from pyspark.sql.functions import to_date

# ------------------------------
# Parse snapshot date
# ------------------------------
parser = argparse.ArgumentParser(description="Inference completed check")
parser.add_argument('--snapshotdate', type=str)
args = parser.parse_args()

# normalize to 1st day of month
snapshot_date = datetime.strptime(args.snapshotdate, "%Y-%m-%d").date().replace(day=1)
snapshot_date_str = snapshot_date.strftime("%Y-%m-%d")

# ------------------------------
# Start Spark
# ------------------------------
spark = pyspark.sql.SparkSession.builder \
    .appName("inference_completed") \
    .master("local[*]") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# ------------------------------
# Load feature store to detect last available snapshot
# ------------------------------
folder_path = "../datamart/gold/feature_store/eng/"
files = [f for f in os.listdir(folder_path) if f.endswith(".parquet")]
files_full_path = [os.path.join(folder_path, f) for f in files]

feature_sdf = spark.read.parquet(*files_full_path).withColumn("snapshot_date", to_date("snapshot_date"))

last_available_date = feature_sdf.select(F.max("snapshot_date")).collect()[0][0]

# normalize last available
last_available_date = last_available_date.replace(day=1)

print(f"Last available snapshot_date: {last_available_date}")

# ------------------------------
# Apply fallback
# ------------------------------
if snapshot_date > last_available_date:
    print(f"⚠ snapshot_date {snapshot_date} has no data → fallback to {last_available_date}")
    snapshot_date = last_available_date
    snapshot_date_str = snapshot_date.strftime("%Y-%m-%d")

# ------------------------------
# Build config (must match inference.py!)
# ------------------------------
config = {}
config["snapshot_date"] = snapshot_date
config["snapshot_date_str"] = snapshot_date_str

# model date = snapshot - 1 year
model_date = snapshot_date - relativedelta(years=1)
model_date = model_date.replace(day=1)
model_date_str = model_date.strftime("%Y-%m-%d")

config["model_date"] = model_date
config["model_date_str"] = model_date_str
config["model_name"] = f"credit_model_{model_date_str.replace('-', '_')}.pkl"

config["predictions_folder"] = f"../datamart/gold/model_predictions/{config['model_name'][:-4]}/"
config["predictions_file"] = (
    f"{config['model_name'][:-4]}_predictions_{snapshot_date_str.replace('-', '_')}.parquet"
)
config["predictions_path"] = config["predictions_folder"] + config["predictions_file"]

pprint.pprint(config)

# ------------------------------
# Check prediction file exists
# ------------------------------
if not os.path.exists(config["predictions_path"]):
    print(f"Prediction file not found: {config['predictions_path']}")
    raise SystemExit("Exiting — model inference output missing.")
else:
    print(f"Prediction file found: {config['predictions_path']}")
    print("Model inference completed successfully.")

spark.stop()
