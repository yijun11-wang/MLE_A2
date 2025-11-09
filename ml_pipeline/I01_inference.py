import os
import glob
import pandas as pd
import pickle
import numpy as np
from datetime import datetime
from dateutil.relativedelta import relativedelta
import pprint
import pyspark
import pyspark.sql.functions as F
from pyspark.sql.functions import col, to_date
import argparse

# ------------------------------
# Parse snapshot date
# ------------------------------
parser = argparse.ArgumentParser(description="Model inference script")
parser.add_argument('--snapshotdate', type=str)
args = parser.parse_args()

# normalize to first day of month
snapshot_date = datetime.strptime(args.snapshotdate, "%Y-%m-%d").date().replace(day=1)
snapshot_date_str = snapshot_date.strftime("%Y-%m-%d")

# ------------------------------
# Start Spark
# ------------------------------
spark = pyspark.sql.SparkSession.builder \
    .appName("inference") \
    .master("local[*]") \
    .getOrCreate()
spark.sparkContext.setLogLevel("ERROR")

# ------------------------------
# Load feature store
# ------------------------------
folder_path_1 = "../datamart/gold/feature_store/eng/"
folder_path_2 = "../datamart/gold/feature_store/cust_fin_risk/"

files_list_1 = glob.glob(folder_path_1 + "*.parquet")
files_list_2 = glob.glob(folder_path_2 + "*.parquet")

feature_store_sdf_1 = spark.read.parquet(*files_list_1).withColumn("snapshot_date", to_date("snapshot_date"))
feature_store_sdf_2 = spark.read.parquet(*files_list_2).withColumn("snapshot_date", to_date("snapshot_date"))

# Determine last available snapshot date
last_available_date = feature_store_sdf_1.select(F.max("snapshot_date")).collect()[0][0]
last_available_date = last_available_date.replace(day=1)

print(f"last available feature snapshot: {last_available_date}")

# ------------------------------
# Apply fallback if needed
# ------------------------------
if snapshot_date > last_available_date:
    print(f"⚠ No data for {snapshot_date}, fallback to {last_available_date}")
    snapshot_date = last_available_date
    snapshot_date_str = snapshot_date.strftime("%Y-%m-%d")

# ------------------------------
# Build config
# ------------------------------
config = {}

# feature snapshot date
config["snapshot_date"] = snapshot_date
config["snapshot_date_str"] = snapshot_date_str

# model date (snapshot - 1 year)
model_date = snapshot_date - relativedelta(years=1)
model_date = model_date.replace(day=1)
model_date_str = model_date.strftime("%Y-%m-%d")

config["model_date"] = model_date
config["model_date_str"] = model_date_str

# model file path
config["model_name"] = f"credit_model_{model_date_str.replace('-','_')}.pkl"
config["model_bank_directory"] = "../model_bank/"
config["model_artefact_filepath"] = os.path.join(config["model_bank_directory"], config["model_name"])

pprint.pprint(config)

# ------------------------------
# Load model (with fallback)
# ------------------------------
model_path = config["model_artefact_filepath"]

if not os.path.exists(model_path):
    print(f"Model {config['model_name']} not found, fallback to latest model in model_bank...")
    available_models = sorted([f for f in os.listdir(config["model_bank_directory"]) if f.endswith(".pkl")])
    latest_model = available_models[-1]
    model_path = os.path.join(config["model_bank_directory"], latest_model)
    print(f"Using latest model instead: {latest_model}")
else:
    print(f"Using model: {config['model_name']}")

with open(model_path, "rb") as f:
    model_artefact = pickle.load(f)

print("Model loaded.")

# ------------------------------
# Extract features
# ------------------------------
features_sdf_1 = feature_store_sdf_1.filter(col("snapshot_date") == snapshot_date)
features_sdf_2 = feature_store_sdf_2.drop("snapshot_date")

features_sdf = features_sdf_1.join(features_sdf_2, on="Customer_ID", how="left")

count_features = features_sdf.count()
print(f"extracted features count = {count_features}, snapshot_date = {snapshot_date}")

if count_features == 0:
    raise ValueError(f"No feature rows found for {snapshot_date}. Pipeline cannot continue.")

features_pdf = features_sdf.toPandas()

# ------------------------------
# Rename features
# ------------------------------
columns_to_exclude = ["Customer_ID", "snapshot_date"]
rename_dict = {col: f"feature_{col}" for col in features_pdf.columns if col not in columns_to_exclude}
features_pdf = features_pdf.rename(columns=rename_dict)

feature_cols = [c for c in features_pdf.columns if c.startswith("feature_")]

# ------------------------------
# Preprocess
# ------------------------------
scaler = model_artefact["preprocessing_transformers"]["stdscaler"]
X_inference = scaler.transform(features_pdf[feature_cols])

# ------------------------------
# Predict
# ------------------------------
model = model_artefact["model"]
y_pred = model.predict_proba(X_inference)[:, 1]

result_df = features_pdf[["Customer_ID", "snapshot_date"]].copy()
result_df["model_name"] = config["model_name"]
result_df["model_predictions"] = y_pred

print(result_df.head())

# ------------------------------
# Save to gold
# ------------------------------
output_dir = f"../datamart/gold/model_predictions/{config['model_name'][:-4]}/"
os.makedirs(output_dir, exist_ok=True)

output_filename = f"{config['model_name'][:-4]}_predictions_{snapshot_date_str.replace('-','_')}.parquet"
output_path = output_dir + output_filename

spark.createDataFrame(result_df).write.mode("overwrite").parquet(output_path)

print(f"Saved predictions to: {output_path}")

spark.stop()
