import pandas as pd
import os

input_path = r'c:/Users/samal/OneDrive/Desktop/Future_ML_01/FutuSalesModel/DataSet/mock_kaggle.csv'
output_path = r'c:/Users/samal/OneDrive/Desktop/Future_ML_01/FutuSalesModel/DataSet/prepared_data.csv'

if not os.path.exists(input_path):
    print(f"Error: File not found at {input_path}")
    exit(1)

try:
    print("Loading data...")
    df = pd.read_csv(input_path)

    print(f"Original shape: {df.shape}")

    # Convert 'data' to datetime
    print("Converting 'data' column to datetime...")
    df['data'] = pd.to_datetime(df['data'])

    # Sort by date
    df = df.sort_values(by='data')

    # check for duplicates
    initial_rows = len(df)
    df = df.drop_duplicates()
    duplicates_removed = initial_rows - len(df)
    if duplicates_removed > 0:
        print(f"Removed {duplicates_removed} duplicate rows.")

    # Check for missing values
    missing_values = df.isnull().sum().sum()
    if missing_values > 0:
        print(f"Found {missing_values} missing values. Forward filling...")
        df = df.fillna(method='ffill')

    # Save prepared data
    print(f"Saving prepared data to {output_path}...")
    df.to_csv(output_path, index=False)
    print("Data preparation complete.")
    print(f"Final shape: {df.shape}")

except Exception as e:
    print(f"An error occurred: {e}")
