# Car Sale Price Prediction

An educational machine-learning project that estimates the selling price of used cars in India. The complete implementation is in one beginner-friendly Jupyter Notebook, from data cleaning through model saving and making a new prediction.

## Problem statement

Given a used car's year, kilometres driven, technical specifications, fuel type, ownership details, and transmission, predict its selling price in Indian rupees (₹).

## Project structure

```text
Car-Sale-Prediction/
├── data/raw/Car details v3.csv       # Original dataset (unchanged)
├── notebooks/car_price_analysis.ipynb # Complete ML workflow
├── models/best_model.joblib          # Saved final pipeline
├── images/                           # Reserved for future exported charts
├── README.md
├── requirements.txt
└── .gitignore
```

## Dataset

- **Source:** CarDekho used-car listings
- **Original size:** 8,128 rows and 13 columns
- **After cleaning:** 6,721 rows and 15 columns
- **Target:** `selling_price`

The notebook removes exact duplicates and rows with no technical specifications, converts text fields such as `1248 CC` and `74 bhp` to numbers, and extracts `brand` and `model` from each listing name. The original CSV is never modified.

## Technologies used

- Python
- Jupyter Notebook
- pandas and NumPy
- Matplotlib and Seaborn
- scikit-learn
- joblib

## Notebook workflow

1. Introduction and problem statement
2. Load and inspect the data
3. Clean data, remove duplicates, and convert data types
4. Explore the data with charts
5. Engineer `brand` and `model` features
6. Select features and create a train/test split
7. Build a leak-free `ColumnTransformer` and `Pipeline`
8. Compare regression algorithms
9. Tune Gradient Boosting with `RandomizedSearchCV`
10. Evaluate the final model with MAE, MSE, RMSE, and R²
11. Inspect actual-vs-predicted and residual plots
12. Save the complete trained pipeline and predict a new car

## Model comparison

All models use the same 80/20 train-test split. Cross-validation and hyperparameter tuning use training data only, while the test set remains unseen until evaluation. The figures below were recalculated from the notebook with `random_state=42`.

| Model | CV RMSE | Test MAE | Test MSE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|
| Extra Trees | ₹175,743 | ₹84,659 | 32,174,043,033 | ₹179,371 | 0.8952 |
| Gradient Boosting | ₹179,538 | ₹83,940 | 19,925,298,503 | ₹141,157 | 0.9351 |
| Random Forest | ₹188,588 | ₹78,476 | 21,829,722,764 | ₹147,749 | 0.9289 |
| Decision Tree | ₹250,316 | ₹94,383 | 33,746,916,826 | ₹183,703 | 0.8901 |
| Ridge Regression | ₹255,883 | ₹120,608 | 57,948,120,704 | ₹240,724 | 0.8112 |
| Linear Regression | ₹262,783 | ₹117,819 | 53,637,978,291 | ₹231,599 | 0.8253 |

The tuned Gradient Boosting model was selected using three-fold cross-validation on training data. Its final evaluation on the held-out test set is:

| MAE | MSE | RMSE | R² Score |
|---:|---:|---:|---:|
| ₹75,035 | 20,410,884,618 | ₹142,867 | 0.9335 |

Best tuned settings: 250 estimators, learning rate 0.08, maximum depth 5, minimum leaf size 5, and full subsampling.

## Installation and running the notebook

```powershell
git clone https://github.com/manavtarashnayak/Car-Sale-Prediction.git
cd Car-Sale-Prediction
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
jupyter notebook notebooks/car_price_analysis.ipynb
```

In Jupyter, choose **Run All Cells**. The notebook automatically writes the trained pipeline to `models/best_model.joblib`. At the end, edit the `new_car_details` dictionary and run the prediction cell to estimate a car's selling price.

## Results and conclusion

The tuned Gradient Boosting pipeline explained about 93.35% of price variation in the held-out test set, with an average absolute error of approximately ₹75,035. It is a useful learning project and price-estimation baseline, but real resale prices can also depend on factors not included here, such as location, accident history, service history, exact variant, and current market conditions.
