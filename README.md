# 🚗 Car Sale Price Prediction

Have you ever wondered how websites estimate the resale price of a used car?

This project uses **Machine Learning (Python & Scikit-learn)** to predict the selling price of a used car in **Indian Rupees (₹)** from real-world car details like manufacturing year, kilometres driven, engine size, horsepower, fuel type, transmission, brand, and model.

---

## 📌 What This Project Does (In Simple Terms)

1. **Reads real car listings** (`8,128` used cars from CarDekho).
2. **Cleans messy text** (turns strings like `"23.4 kmpl"`, `"1248 CC"`, and `"190Nm@ 2000rpm"` into clean numbers).
3. **Explores the data (EDA)** to see what makes a car more or less expensive.
4. **Teaches multiple ML models** to predict car prices—without letting the models "cheat" on the test set (zero data leakage).
5. **Saves the best model** (`models/best_model.joblib`) and provides a ready-to-use script (`src/predict.py`) so you can type in any car's details and get an instant price estimate.

---

## 📂 Project Folder Guide

```text
Car-Sale-Prediction/
│
├── data/
│   └── raw/
│       └── Car details v3.csv          # Original CarDekho dataset (8,128 cars)
│
├── notebooks/
│   └── car_price_analysis.ipynb        # Step-by-step notebook with all charts & experiments
│
├── images/                             # Charts exported from the notebook for quick viewing
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                # Data cleaning & feature preparation
│   ├── train.py                        # Trains, compares, tunes & saves the best model
│   └── predict.py                      # Predicts price for a new car from the terminal
│
├── models/
│   ├── best_model.joblib               # Saved trained pipeline (created when you run train.py)
│   └── training_metrics.json           # Saved scores from all tested models
│
├── README.md                           # You are here!
├── requirements.txt                    # Python libraries needed to run the project
└── .gitignore                          # Tells Git which heavy/local files to skip
```

---

## 📊 About the Dataset

- **Source:** CarDekho Used Cars Dataset (`data/raw/Car details v3.csv`)
- **Time Range:** Cars manufactured between `1994` and `2020`
- **Original Size:** `8,128` rows × `13` columns
- **After Cleaning:** `6,721` rows × `15` columns (including `brand` and `model` extracted from `name`)

### What Information Do We Feed the Model?

| Column | Example | Meaning |
|---|---|---|
| `year` | `2017` | Year the car was manufactured |
| `km_driven` | `45000` | Total distance driven (in km) |
| `fuel` | `Diesel` | Fuel type (`Diesel`, `Petrol`, `CNG`, `LPG`) |
| `seller_type` | `Individual` | Who is selling (`Individual`, `Dealer`, `Trustmark Dealer`) |
| `transmission` | `Manual` | Gear type (`Manual` or `Automatic`) |
| `owner` | `First Owner` | Previous owners (`First`, `Second`, `Third`, `Fourth & Above`, `Test Drive Car`) |
| `mileage` | `26.59` | Fuel efficiency (`kmpl` or `km/kg`) |
| `engine` | `1248` | Engine size (`CC`) |
| `max_power` | `74` | Engine horsepower (`bhp`) |
| `torque` | `190` | Pulling power converted consistently to `Nm` |
| `seats` | `5` | Number of seats |
| `brand` *(new)* | `Maruti` | Extracted from `name` (`31` unique brands) |
| `model` *(new)* | `Swift` | Extracted from `name` (`199` unique primary model names) |
| **`selling_price`** | `660000` | **Target:** What we want to predict (in ₹) |

---

## 🧹 Step 1: How We Cleaned the Data

Real-world datasets are messy. Inside [`src/preprocessing.py`](src/preprocessing.py), we cleaned the data in 5 steps:

1. **Removed duplicate rows:** Dropped `1,202` exact repeat listings (`8,128 -> 6,926` rows).
2. **Dropped empty-spec rows:** Removed `205` rows where all 5 technical specs (`mileage`, `engine`, `max_power`, `torque`, `seats`) were blank (`6,926 -> 6,721` rows).
3. **Extracted numbers from text:** Turned `"23.4 kmpl"` into `23.4`, `"1248 CC"` into `1248`, and `"74 bhp"` into `74`.
4. **Fixed mixed units in `torque`:** Some listings used `kgm` instead of `Nm`. Genuine `kgm` values (`< 60`) were converted to `Nm` (`× 9.80665`) so every row uses the same unit.
5. **Handled impossible zeros:** Replaced `0` in `mileage` and `max_power` with `NaN` (missing), because a working car cannot have 0 horsepower or 0 mileage.

*Remaining missing values after cleaning (`mileage: 18`, `engine: 3`, `max_power: 4`, `torque: 4`, `seats: 3`) are filled automatically using the training median inside our pipeline.*

---

## 🔍 Step 2: What We Discovered in EDA (Exploratory Data Analysis)

- **Price spread:** Most cars are affordable, while a few luxury cars push the average up:
  - **Median price:** `₹4.20 lakh` (`₹4,20,000`)
  - **Mean (average) price:** `₹5.26 lakh` (`₹5,26,238`)
  - **Highest price:** `₹1.00 crore` (`₹1,00,00,000`)
- **What pushes price UP the most?**
  - **Engine Power (`max_power`, correlation `0.6923`)** and **Torque (`0.6272`)**: Stronger engines strongly mean higher prices.
  - **Engine Size (`engine`, `0.4429`)** and **Newer Year (`year`, `0.4274`)**: Newer cars and bigger engines sell for more.
  - **Automatic Transmission:** Automatic cars have a median price of `₹8.50 lakh`, more than double Manual cars (`₹4.00 lakh`).
  - **Diesel vs Petrol:** Diesel cars (`median ₹5.25 lakh`) generally cost more than Petrol (`median ₹3.20 lakh`).
  - **Fewer Previous Owners:** `First Owner` cars (`median ₹5.00 lakh`) sell for much more than `Fourth & Above Owner` cars (`median ₹1.85 lakh`).
- **What pushes price DOWN?**
  - **Older cars** and **higher `km_driven` (`-0.1613`)** tend to sell for less.
  - Interestingly, **`mileage` has a slight negative correlation (`-0.1082`)**—not because buyers hate fuel efficiency, but because expensive luxury cars and large SUVs have big engines that consume more fuel!

### Visual Highlights from EDA

#### 1. Selling Price Distribution (Right-Skewed)
Most used cars sell between ₹2.5 lakh and ₹6.5 lakh, with a long tail of luxury vehicles reaching ₹1 crore.

![Selling Price Distribution and Boxplot](images/selling_price_distribution.png)

#### 2. Transmission, Seller Type & Owner History vs Price
Automatic cars, dealer listings, and first-owner vehicles clearly command higher median resale prices.

![Categorical Features vs Selling Price](images/categorical_price_analysis.png)

#### 3. How Numerical Features Correlate with Each Other
Darker red boxes show strong positive relationships—notice how `max_power` (`0.69`) and `torque` (`0.63`) stand out against `selling_price`.

![Numerical Feature Correlation Heatmap](images/correlation_heatmap.png)

---

## ⚙️ Step 3: Feature Engineering & Avoiding Data Leakage

### 1. Extracting `brand` and `model`
From a name like `"Land Rover Discovery Sport TD4 SE"`, we extract:
- `brand`: `"Land Rover"` (31 brands total)
- `model`: `"Discovery"` (199 primary model tokens total)

Since computers need numbers rather than text, we use **One-Hot Encoding** (`OneHotEncoder`). Because `model` has `199` different names—many appearing only once or twice—we group rare models (`< 5` training cars) into an `"infrequent"` category (`min_frequency=5`). This prevents the model from memorizing rare car names while keeping common models like `Swift`, `Alto`, `i20`, and `Innova` distinct.

### 2. Why We Split First ("No Data Leakage")
Think of the **test set** (`20%` = `1,345` cars) as a **final exam**. We split the data into `80%` training (`5,376` cars) and `20%` testing (`1,345` cars) **before** computing any medians, averages, or encodings. Our Scikit-learn `ColumnTransformer` learns those rules *only* from the training set.

---

## 🤖 Step 4: Models Tested & Results

### Quick Guide to the Metrics (For Beginners)

- **MAE (Mean Absolute Error):** Average error in rupees. *Example: MAE of `₹73,942` means predictions are typically off by ~₹74k.* (Lower is better)
- **RMSE (Root Mean Squared Error):** Similar to MAE, but punishes big mistakes much more heavily. (Lower is better)
- **R² Score:** How well the model explains price differences. `0.0` means no better than guessing the average price; `1.0` means perfect predictions. (Higher is better)
- **Log Target (`log1p`):** Cars lose value by *percentages* each year (e.g., ~15% per year), not a fixed rupee amount. Training Linear Regression on `log(price)` instead of raw `price` lets a straight line capture percentage depreciation—jumping its Test R² from `0.8253` to `0.9215`!

### All Models Compared (5-Fold Cross-Validation + Test Set)

| Model | Target Scale | CV R² | CV RMSE (₹) | CV MAE (₹) | Train R² | Test R² | Test RMSE (₹) | Test MAE (₹) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Dummy Regressor (Just guesses average) | Raw | -0.0005 | 5,14,574 | 2,91,478 | 0.0000 | -0.0003 | 5,54,133 | 2,97,203 |
| Linear Regression | Raw | 0.7561 | 2,52,935 | 1,22,710 | 0.8244 | 0.8253 | 2,31,599 | 1,17,819 |
| Linear Regression | Log (`log1p`) | 0.9044 | 1,57,800 | 77,448 | 0.9325 | 0.9215 | 1,55,208 | 77,719 |
| Ridge Regression (`alpha=0.5`) | Log (`log1p`) | 0.9015 | 1,59,757 | 78,085 | 0.9272 | 0.9158 | 1,60,738 | 78,722 |
| Decision Tree | Raw | 0.7870 | 2,33,555 | 1,00,749 | 0.9992 | 0.8835 | 1,89,116 | 99,171 |
| Decision Tree | Log (`log1p`) | 0.8462 | 2,01,000 | 98,098 | 0.9992 | 0.9028 | 1,72,768 | 97,917 |
| Random Forest (`200` trees) | Raw | 0.8839 | 1,73,213 | 78,967 | 0.9844 | 0.9291 | 1,47,572 | 78,708 |
| Random Forest (`200` trees) | Log (`log1p`) | 0.8860 | 1,70,592 | 77,479 | 0.9805 | 0.9250 | 1,51,770 | 78,210 |
| Extra Trees (`200` trees) | Raw | 0.8891 | 1,69,154 | 79,565 | 0.9992 | 0.8965 | 1,78,206 | 83,996 |
| Extra Trees (`200` trees) | Log (`log1p`) | 0.8902 | 1,67,781 | 78,312 | 0.9992 | 0.9012 | 1,74,173 | 82,533 |
| Gradient Boosting | Raw | 0.8917 | 1,67,469 | 85,587 | 0.9494 | 0.9351 | 1,41,157 | 83,940 |
| Gradient Boosting | Log (`log1p`) | 0.8775 | 1,76,903 | 81,072 | 0.9122 | 0.8961 | 1,78,619 | 86,360 |

### After Hyperparameter Tuning (`RandomizedSearchCV` on Train Data Only)

| Tuned Model | CV R² | CV RMSE (₹) | CV MAE (₹) | Train R² | Test R² | Test RMSE (₹) | Test MAE (₹) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **🏆 Tuned Gradient Boosting (Raw)** | **0.8973** | **1,61,943** | **75,048** | **0.9783** | **0.9328** | **1,43,599** | **73,942** |
| Tuned Random Forest (Raw) | 0.8845 | 1,72,580 | 77,585 | 0.9749 | 0.9289 | 1,47,759 | 77,031 |
| Tuned Extra Trees (Raw) | 0.8839 | 1,72,945 | 76,894 | 0.9894 | 0.8935 | 1,80,837 | 79,224 |

### Why We Chose `Tuned Gradient Boosting (Raw)`

- **Lowest typical error:** Best 5-fold CV MAE (`₹75,048`) and best Test MAE (`₹73,942`) out of all 15 models tested.
- **High accuracy:** Explains **`93.28%`** (`Test R² = 0.9328`) of price variation on unseen test cars.
- **Safe on newer years:** Unlike `Linear Regression (Log Target)`—which grows exponentially if given a year like `2025`—tree ensembles stay realistic and bounded.
- **What mattered most to the model?** `torque` (`34.0%`), `max_power` (`28.9%`), and `year` (`21.1%`) accounted for over `84%` of the model's predictive power!

### Visual Model Performance & Diagnostics

#### Model Comparison & Overfitting Check
Notice how `Decision Tree` and `Extra Trees` memorize the training set (`Train R² ≈ 0.999`) while dropping on the test set, whereas `Gradient Boosting` generalizes smoothly.

![Model Comparison and Overfitting Check](images/model_comparison.png)

#### Actual vs Predicted Prices & Residual Errors
Most predictions hug the ideal diagonal (`y = x`) tightly, with residuals centered cleanly around `0`.

![Actual vs Predicted and Residual Plots](images/actual_vs_predicted_residuals.png)

#### Top 15 Most Important Features
Engine pulling power (`torque`), horsepower (`max_power`), and manufacturing `year` dominate the model's price estimates.

![Top 15 Feature Importances](images/feature_importance.png)

---

## 🛠️ How to Run This Project on Your Computer

### 1. Download the Repo & Install Libraries

Open PowerShell (Windows) or Terminal (Mac/Linux):

```powershell
git clone https://github.com/manavtarashnayak/Car-Sale-Prediction.git
cd Car-Sale-Prediction

# Create and activate a virtual environment
python -m venv venv
.\venv\Scripts\Activate.ps1

# Install required packages
pip install -r requirements.txt
```

### 2. Train the Model

This cleans the dataset, runs cross-validation, tunes the models, prints the comparison table, and saves `models/best_model.joblib`:

```powershell
python src/train.py
```

### 3. Predict a Car's Price

**Option A — Run the built-in example:**
```powershell
python src/predict.py
```

Output:
```text
Input car details: {'name': 'Maruti Swift Dzire VDI', 'year': 2017, 'km_driven': 45000, 'fuel': 'Diesel', 'seller_type': 'Individual', 'transmission': 'Manual', 'owner': 'First Owner', 'mileage': '26.59 kmpl', 'engine': '1248 CC', 'max_power': '74 bhp', 'torque': '190Nm@ 2000rpm', 'seats': 5}
Predicted Selling Price: INR 660,033 (approx. 6.60 lakh)
```

**Option B — Test your own car:**
```powershell
python src/predict.py `
  --name "Hyundai i20 Sportz 1.2" `
  --year 2018 `
  --km-driven 32000 `
  --fuel Petrol `
  --seller-type Individual `
  --transmission Manual `
  --owner "First Owner" `
  --mileage "18.6 kmpl" `
  --engine "1197 CC" `
  --max-power "81.86 bhp" `
  --torque "114.7Nm@ 4000rpm" `
  --seats 5
```

### 4. View the Full Analysis Notebook

Open [`notebooks/car_price_analysis.ipynb`](notebooks/car_price_analysis.ipynb) in VS Code or Jupyter to see every plot, residual diagnostic, and step-by-step explanation.

---

## ⚠️ Limitations & Future Ideas

- **Older Market Snapshot (`1994–2020`):** Prices reflect listings up to `2020`; newer models and inflation require retraining on fresh data.
- **Missing Real-World Details:** The dataset does not include city/state registration, accident history, service records, or exact car condition, which also affect real resale value.
- **Luxury Cars (> ₹30 lakh):** Because very expensive cars are rare in the dataset, prediction errors are larger for luxury vehicles than for everyday cars.
- **Next Steps:** Build a simple web app (e.g., Streamlit or FastAPI) on top of `src/predict.py` and retrain with newer used-car listings.

---

## 🧰 Built With

Python 3.14 • Pandas • NumPy • Matplotlib • Seaborn • Scikit-learn • Joblib • Jupyter
