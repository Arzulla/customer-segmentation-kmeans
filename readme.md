
## What the Model Does

- Loads `customer_segmentation.csv`
- Cleans and prepares data (drops rows missing required fields)
- Engineers features like:
  - `Age` (computed from current year and `Year_Birth`)
  - `Total_Spending` (sum of spending columns)
  - `Customer_Since` (days since `Dt_Customer`)
  - `AcceptedAny` (whether any campaign was accepted)
- Uses `StandardScaler` to normalize features
- Trains **KMeans** with `n_clusters=6`
- Saves:
  - trained KMeans model (`.pkl`)
  - scaler (`.pkl`)
  - metadata (feature list + columns used)

## Features Used for Clustering

The model trains on these features:

- `Age`
- `Income`
- `Total_Spending`
- `NumWebPurchases`
- `NumStorePurchases`
- `NumWebVisitsMonth`
- `Recency`

## Requirements

- Python 3.10+ recommended
- Dependencies:
  - pandas
  - scikit-learn
  - joblib

Install:

```bash
pip install -r requirements.txt