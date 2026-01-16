import pandas as pd
import os

file_path = r'c:/Users/samal/OneDrive/Desktop/Future_ML_01/FutuSalesModel/DataSet/mock_kaggle.csv'

if not os.path.exists(file_path):
    print(f"Error: File not found at {file_path}")
    exit(1)

try:
    df = pd.read_csv(file_path)
    print("--- First 5 rows ---")
    print(df.head())
    print("\n--- Info ---")
    print(df.info())
    print("\n--- Description ---")
    print(df.describe())
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    print("\n--- Duplicates ---")
    print(df.duplicated().sum())

except Exception as e:
    print(f"An error occurred: {e}")
