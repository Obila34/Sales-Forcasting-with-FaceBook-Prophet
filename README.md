# Future Sales Prediction with Prophet

This project demonstrates a time-series forecasting pipeline using Facebook's Prophet library. It predicts future sales based on historical data, showcasing data preparation, model training, and forecasting visualization.

## Project Structure

- **`FutuSalesModel/DataSet/`**: Contains the input dataset (`mock_kaggle.csv`) and generated files.
- **`FutuSalesModel/inspect_data.py`**: A script to load and inspect the raw dataset (statistics, missing values, duplicates).
- **`FutuSalesModel/prepare_data.py`**: Preprocesses the raw data:
    - Converts dates to the correct format.
    - Sorts by date.
    - Removes duplicates.
    - Fills missing values using forward fill.
    - Saves the cleaned data to `prepared_data.csv`.
- **`FutuSalesModel/run_forecast.py`**: The main forecasting script:
    - Loads the prepared data.
    - Trains a Prophet model.
    - Generates a 90-day future forecast.
    - Merges actuals with predictions.
    - Exports results to `forecast_results.csv`.

## Getting Started

### Prerequisites

- Python 3.x
- Libraries listed in `requirements.txt`:
  - `pandas`
  - `prophet`

### Installation

1. Clone the repository:
   ```bash
   git clone <your-repo-url>
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

### Usage

1. **Inspect Data**:
   ```bash
   python FutuSalesModel/inspect_data.py
   ```

2. **Prepare Data**:
   ```bash
   python FutuSalesModel/prepare_data.py
   ```

3. **Run Forecast**:
   ```bash
   python FutuSalesModel/run_forecast.py
   ```

## Results

The model outputs a CSV file `forecast_results.csv` containing:
- `Date`: The date of the observation/prediction.
- `Predicted_Sales`: The model's sales forecast.
- `Lower_Bound` / `Upper_Bound`: Confidence intervals for the prediction.
- `Actual_Sales`: The historical actual sales data (where available).
- `Type`: Indicates if the row is 'Historical' or 'Forecast'.

## Insights & Learnings

This project explores the power of **Facebook Prophet** for time-series data. Key takeaways included understanding additive regression models, handling seasonality, and the importance of clean data pipelines for accurate machine learning predictions.
