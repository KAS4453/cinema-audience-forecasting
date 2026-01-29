# Cinema Audience Forecasting

This repository contains an end-to-end machine learning pipeline for forecasting **daily cinema audience counts**. The solution is implemented as a **single Jupyter Notebook** and follows a **time-series regression** approach using historical visits, booking activity, POS sales, calendar information, and theater metadata.

The workflow is designed for a **Kaggle-style environment** and produces a valid `submission.csv` file for the competition.

---

## Problem Description

The objective is to predict `audience_count` for each **(book_theater_id, show_date)** pair.

This is a **time-series forecasting** problem with:

* Strong weekly seasonality
* Theater-specific attendance patterns

---

## Repository Structure

```
.
├── 22f3000668-notebook-t32025.ipynb
├── submission.csv
```

### 22f3000668-notebook-t32025.ipynb

Complete notebook containing:

* Data loading and preprocessing
* Dummy baseline model
* Exploratory Data Analysis (EDA)
* Feature engineering
* Model training and evaluation
* Ensembling and submission generation

### submission.csv

Final prediction file in the required competition format.

---

## Data Used

The notebook uses the following datasets provided by the competition:

* BookNow visit logs
* BookNow booking logs
* CinePOS booking logs
* Theater metadata (BookNow and CinePOS)
* Theater ID mapping between BookNow and CinePOS
* Date information (day of week)
* Sample submission file

All datasets are loaded from the Kaggle `/input/` directory.

---

## Baseline Model

A simple baseline is implemented to validate the pipeline:

* Average audience count per `(theater, day_of_week)`
* Global mean fallback for unseen combinations

This baseline serves as a reference point for evaluating more advanced models.

---

## Exploratory Data Analysis

Key findings from EDA:

* Audience counts are highly right-skewed
* A small number of theaters contribute a large share of total traffic
* Strong weekly seasonality, with weekends showing higher attendance
* Seasonal variations across months
* Temporal dependence is stronger than raw calendar features

These observations motivate the use of **lag** and **rolling** features.

---

## Feature Engineering

The final dataset includes the following feature groups:

### Temporal Features

* Day
* Month
* Year
* Day of year
* Weekend indicator

### Lag Features

* Audience lags at 1, 7, and 14 days per theater

### Rolling Statistics

* Rolling mean and standard deviation over 3, 7, and 14 days

### Booking-Based Features

* Rolling sums of BookNow bookings
* Rolling sums of POS ticket sales
* Booking counts

### Theater Metadata

* Theater type
* Theater area
* Latitude and longitude

All features are constructed in a **time-safe manner** to avoid data leakage.

---

## Train–Validation Split

* Time-aware split is used
* Last **20% of dates** held out for validation
* No random shuffling

This setup reflects real-world forecasting conditions.

---

## Models Trained

The following models are trained and evaluated:

* `RandomForestRegressor`
* `GradientBoostingRegressor`
* `LinearSVR`
* Tuned Random Forest (GridSearch with `TimeSeriesSplit`)

### Evaluation Metrics

* R² score
* Mean Absolute Error (MAE)
* Root Mean Squared Error (RMSE)

---

## Ensembling Strategy

Final predictions are generated using a simple **averaging ensemble** of:

* Tuned Random Forest
* Base Random Forest
* Gradient Boosting
* LinearSVR

This reduces variance and improves stability compared to individual models.

* Predictions are clipped at zero
* Outputs are rounded to integers

---

## Validation Performance (Final Ensemble)

* **Validation R²**: ~0.49
* **Validation MAE**: ~16.2

Lag-based and rolling features are the strongest predictors.

---

## Test-Time Handling

Since future dates do not have true lag values:

* Last known theater-level statistics are reused
* Theater means and global means are used as fallback
* Feature columns are reconstructed to exactly match training

This ensures consistency between training and inference.

---

## How to Run

### On Kaggle

No setup is required.

1. Open the notebook
2. Run all cells sequentially

### Locally

1. Clone the repository
2. Install dependencies:

```bash
pip install numpy pandas matplotlib seaborn scikit-learn
```

3. Update dataset paths if not using Kaggle
4. Run the notebook sequentially

---

## Notes

* The notebook prioritizes clarity and reproducibility
* Grid search is intentionally kept small to manage compute usage
* The pipeline can be extended with additional models or features

---

## Author

**Kunwar Arpit Singh**
