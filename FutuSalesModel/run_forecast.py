import pandas as pd
from prophet import Prophet
import os

# Define paths
data_path = r'c:/Users/samal/OneDrive/Desktop/Future_ML_01/FutuSalesModel/DataSet/prepared_data.csv'
output_path = r'c:/Users/samal/OneDrive/Desktop/Future_ML_01/FutuSalesModel/DataSet/forecast_results.csv'

if not os.path.exists(data_path):
    print(f"Error: {data_path} not found.")
    exit(1)

print("Loading data...")
df = pd.read_csv(data_path)
df['data'] = pd.to_datetime(df['data'])

# Prophet requires columns 'ds' and 'y'
df_prophet = df[['data', 'venda']].rename(columns={'data': 'ds', 'venda': 'y'})

print("Training Prophet model...")
model = Prophet()
model.fit(df_prophet)

print("Forecasting next 90 days...")
future = model.make_future_dataframe(periods=90)
forecast = model.predict(future)

# Prepare export
print("Preparing export file...")
forecast_export = forecast[['ds', 'yhat', 'yhat_lower', 'yhat_upper']].copy()
forecast_export.columns = ['Date', 'Predicted_Sales', 'Lower_Bound', 'Upper_Bound']

actuals = df_prophet.rename(columns={'ds': 'Date', 'y': 'Actual_Sales'})
final_df = pd.merge(forecast_export, actuals, on='Date', how='left')

final_df['Type'] = 'Forecast'
final_df.loc[~final_df['Actual_Sales'].isna(), 'Type'] = 'Historical'

final_df.to_csv(output_path, index=False)
print(f"Forecast saved to {output_path}")
print(final_df.tail())
