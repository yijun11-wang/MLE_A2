import argparse
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import glob
import pyspark
from pyspark.sql import SparkSession

# ======================================================
# PSI FUNCTIONS
# ======================================================
def calculate_psi(expected, actual, buckets=10):
    try:
        quantiles = np.percentile(expected, np.arange(0, 100, 100 / buckets))
        expected_counts = np.histogram(expected, bins=quantiles)[0] / len(expected)
        actual_counts   = np.histogram(actual, bins=quantiles)[0] / len(actual)
        psi = np.sum((expected_counts - actual_counts) * np.log(expected_counts / actual_counts))
        return psi
    except:
        return np.nan


def compute_psi_over_time(df, feature, baseline_month):
    df_base = df[df.snapshot_date == baseline_month][feature]
    psi_list = []
    for month in sorted(df.snapshot_date.unique()):
        df_curr = df[df.snapshot_date == month][feature]
        psi = calculate_psi(df_base, df_curr)
        psi_list.append((month, psi))
    return pd.DataFrame(psi_list, columns=["month", "psi"])


# ======================================================
# FEATURE DRIFT HEATMAP
# ======================================================
def feature_drift_heatmap(df, feature_cols, baseline_month, save_path):
    psi_matrix = {}
    for feature in feature_cols:
        psi_df = compute_psi_over_time(df, feature, baseline_month)
        psi_matrix[feature] = psi_df["psi"].values

    psi_mat = pd.DataFrame(psi_matrix, index=sorted(df.snapshot_date.unique()))

    plt.figure(figsize=(18, 7))
    sns.heatmap(psi_mat.T, cmap="Reds")
    plt.title("Feature Drift Heatmap (PSI)")
    plt.xlabel("Month")
    plt.ylabel("Feature")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "feature_drift_heatmap.png"))
    plt.close()

    return psi_mat


# ======================================================
# PREDICTION DISTRIBUTION SHIFT
# ======================================================
def prediction_distribution_shift(df_pred, save_path):
    plt.figure(figsize=(12, 5))
    for month in sorted(df_pred.snapshot_date.unique()):
        sns.kdeplot(
            df_pred[df_pred.snapshot_date == month]["model_predictions"],
            label=str(month)
        )
    plt.legend()
    plt.title("Prediction Distribution Shift Over Time")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "prediction_distribution_shift.png"))
    plt.close()


# ======================================================
# CUSTOMER OVERLAP MONITOR
# ======================================================
def customer_overlap_monitor(df_feat, df_pred, save_path):
    result = []

    months = sorted(df_feat.snapshot_date.unique())
    for m in months:
        f_ids = set(df_feat[df_feat.snapshot_date == m]["Customer_ID"])
        p_ids = set(df_pred[df_pred.snapshot_date == m]["Customer_ID"])
        overlap = len(f_ids & p_ids) / max(len(f_ids), 1)
        result.append([m, len(f_ids), len(p_ids), overlap])

    overlap_df = pd.DataFrame(result, columns=["month", "feature_count", "pred_count", "overlap_ratio"])

    plt.figure(figsize=(12, 5))
    plt.plot(overlap_df["month"], overlap_df["overlap_ratio"], marker="o")
    plt.title("Customer Overlap Trend")
    plt.tight_layout()
    plt.savefig(os.path.join(save_path, "customer_overlap_trend.png"))
    plt.close()

    return overlap_df


# ======================================================
# MAIN PIPELINE ENTRY
# ======================================================
def main(snapshotdate):

    # 1. Save directory
    save_path = "../datamart/gold/model_stability_monitor/"
    os.makedirs(save_path, exist_ok=True)

    # 2. init spark
    spark = SparkSession.builder.master("local[*]").appName("stability").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")

    # -------------------------------------------------------------------
    # 3. LOAD FEATURE STORE (all months)
    # -------------------------------------------------------------------
    print(">>> Loading feature store...")
    eng_files = glob.glob("../datamart/gold/feature_store/eng/*.parquet")
    risk_files = glob.glob("../datamart/gold/feature_store/cust_fin_risk/*.parquet")

    feat_sdf_eng = spark.read.parquet(*eng_files)
    feat_sdf_risk = spark.read.parquet(*risk_files)

    features_sdf = feat_sdf_eng.join(
    feat_sdf_risk,
    on=["Customer_ID", "snapshot_date"],
    how="inner"
    )

    features = features_sdf.toPandas()
    features["snapshot_date"] = pd.to_datetime(features["snapshot_date"]).dt.date

    # -------------------------------------------------------------------
    # 4. LOAD PREDICTION STORE (all months)
    # -------------------------------------------------------------------
    print(">>> Loading predictions...")
    pred_dirs = glob.glob("../datamart/gold/model_predictions/*/*.parquet")

    pred_sdf = spark.read.parquet(*pred_dirs)
    predictions = pred_sdf.toPandas()
    predictions["snapshot_date"] = pd.to_datetime(predictions["snapshot_date"]).dt.date

    # 5. Choose baseline month
    baseline_month = features["snapshot_date"].min()

    # =====================================================
    # RUN MONITORS
    # =====================================================
    feature_cols = [c for c in features.columns if c not in ["Customer_ID", "snapshot_date"]]

    psi_matrix = feature_drift_heatmap(features, feature_cols, baseline_month, save_path)
    prediction_distribution_shift(predictions, save_path)
    overlap_df = customer_overlap_monitor(features, predictions, save_path)

    # Save summary
    drift_report = {
        "psi_matrix": psi_matrix,
        "overlap_df": overlap_df
    }
    pd.to_pickle(drift_report, os.path.join(save_path, "stability_report.pkl"))

    print(">>> Stability monitoring completed!")
    spark.stop()


# ======================================================
# CLI ENTRY
# ======================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshotdate", type=str, required=True)
    args = parser.parse_args()
    main(args.snapshotdate)
