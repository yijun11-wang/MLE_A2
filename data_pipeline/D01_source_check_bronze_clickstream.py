import os
from datetime import date, datetime, timedelta
import pandas as pd
import argparse

# --------------------------------
# Parse Command Line Arguments
# --------------------------------
parser = argparse.ArgumentParser(description="Data pipeline start script for data source checks.")
parser.add_argument('--snapshotdate', type=str, help='The snapshot date for the data checks (YYYY-MM-DD).')
args = parser.parse_args()
current_date_str = args.snapshotdate
current_date = datetime.strptime(current_date_str, '%Y-%m-%d').date()

# --------------------------------
# Data Source Directory Check
# --------------------------------
data_dir = "../data"

print(f"Checking Data Source Directory: {data_dir}...")
if not os.path.exists(data_dir):
    print(f"Data Source Directory '{data_dir}' does not exist. Please check the data source path.")
    raise SystemExit("Exiting the program due to missing data source directory.")
print(f"Data Source Directory '{data_dir}' exists.")

# --------------------------------
# Label Data Source Check
# --------------------------------
print("Checking Bronze Data Source 1...")
bronze_csv_path_1 = os.path.join(data_dir, "feature_clickstream.csv")
if not os.path.exists(bronze_csv_path_1):
    print(f"Bronze Data Source 1 '{bronze_csv_path_1}' does not exist. Please check the bronze data source.")
    raise SystemExit("Exiting the program due to missing label data source.")
print(f"Bronze Data Source 1 '{bronze_csv_path_1}' exists.")

# check if current date's data is ready
bronze_pdf = pd.read_csv(bronze_csv_path_1)
bronze_pdf['snapshot_date'] = pd.to_datetime(bronze_pdf['snapshot_date'])

last_available_date = bronze_pdf['snapshot_date'].max().date()

if last_available_date < current_date:
    print(f"Data for {current_date} not ready. Last available snapshot is {last_available_date}.")
    print(f"Using {last_available_date} instead for downstream processing.")
    # fallback: replace current_date with last available date
    current_date = last_available_date
else:
    print(f"Current date's data is ready. Last available snapshot is {last_available_date}.")


print("All label data source checks passed successfully.")

