# Car Sale Price Prediction

An end-to-end supervised Machine Learning regression project that predicts the resale price of used cars in **Indian Rupees (INR)** using vehicle specifications, ownership history, fuel type, transmission, brand, and model features extracted from the CarDekho dataset.

---

## Project Overview

Accurately estimating the fair resale value of a pre-owned vehicle is challenging because prices depend on non-linear interactions between vehicle age, usage, engine power, fuel efficiency, brand reputation, and transmission type, alongside a strongly right-skewed price distribution. This project builds a reproducible, leakage-free Scikit-learn pipeline from raw data cleaning and exploratory analysis through cross-validated model selection, hyperparameter tuning, serialization, and CLI inference.

### Problem Statement

Given structured attributes of a used-car listing (manufacturing year, kilometres driven, fuel type, seller type, transmission, ownership count, mileage, engine displacement, max power, torque, seats, and vehicle title), predict its continuous `selling_price` in INR.

### Project Objectives

1. Clean noisy string-formatted technical columns (`mileage`, `engine`, `max_power`, `torque`) and remove duplicate or uninformative records without discarding valid luxury vehicles.
2. Conduct comprehensive Exploratory Data Analysis (EDA) across numerical and categorical features.
3. Engineer meaningful features (`brand`, `model`) and design a leak-free Scikit-learn `ColumnTransformer` preprocessing pipeline fitted strictly on training data.
4. Compare multiple regression baselines, tree ensembles, and `log1p` target transformations using 5-fold cross-validation (`KFold`).
5. Tune top-performing ensembles with `RandomizedSearchCV` while keeping the test split untouched during model selection.
6. Package the complete preprocessing and prediction workflow into modular Python scripts (`src/`) and a serialized Joblib pipeline (`models/best_model.joblib`).

---

## Dataset Description & Source

- **File:** `data/raw/Car details v3.csv`
- **Source:** CarDekho Used Cars Dataset (Indian automotive listings, 1994–2020)
- **Raw Shape:** `8,128` rows × `13` columns
- **Cleaned Shape:** `6,721` rows × `15` columns (including engineered `brand` and `model`)

### Features Used

| Feature | Type | Description |
|---|---|---|
| `year` | Numerical | Manufacturing year (`1994`–`2020`) |
| `km_driven` | Numerical | Total distance driven in kilometres |
| `mileage` | Numerical | Fuel efficiency extracted in `kmpl` / `km/kg` |
| `engine` | Numerical | Engine displacement in cubic centimetres (`CC`) |
| `max_power` | Numerical | Maximum engine power in `bhp` |
| `torque` | Numerical | Engine torque converted consistently to `Nm` |
| `seats` | Numerical | Seating capacity |
| `fuel` | Categorical | `Diesel`, `Petrol`, `CNG`, `LPG` |
| `seller_type` | Categorical | `Individual`, `Dealer`, `Trustmark Dealer` |
| `transmission` | Categorical | `Manual`, `Automatic` |
| `owner` | Categorical | `First Owner`, `Second Owner`, `Third Owner`, `Fourth & Above Owner`, `Test Drive Car` |
| `brand` | Engineered (from `name`) | Manufacturer name (`31` unique brands, handling `Land Rover`, `Ashok Leyland`, `Mercedes-Benz`) |
| `model` | Engineered (from `name`) | Primary car model token (`199` unique tokens; rare models `< 5` train rows grouped) |
| **`selling_price`** | **Target** | Resale price in Indian Rupees (`₹29,999` to `₹1,00,00,000`) |

---

## Technologies & Libraries

- **Language:** Python 3.14.2
- **Data Manipulation:** Pandas, NumPy
- **Visualization:** Matplotlib, Seaborn
- **Machine Learning:** Scikit-learn (`ColumnTransformer`, `Pipeline`, `TransformedTargetRegressor`, `RandomizedSearchCV`, `KFold`)
- **Model Persistence:** Joblib
- **Interactive Analysis:** Jupyter Notebook

---

## Data Cleaning Process

Implemented reproducibly in [`src/preprocessing.py`](src/preprocessing.py) (`clean_car_dataframe`):

1. **Deduplication:** Removed `1,202` exact duplicate rows (`8,128 -> 6,926`).
2. **Missing Spec Filtering:** Removed rows where all five technical columns (`mileage`, `engine`, `max_power`, `torque`, `seats`) were simultaneously missing (`6,926 -> 6,721`).
3. **Unit Extraction:** Parsed floating-point values from `mileage`, `engine`, and `max_power`.
4. **Torque Normalization:** Converted `torque` values to Newton-metres (`Nm`), multiplying genuine `kgm` entries (`< 60` without `nm`) by `9.80665` while preserving CarDekho rows whose numeric prefix was already in `Nm`.
5. **Invalid Zero Handling:** Replaced invalid `0` values in `mileage` and `max_power` with `NaN` (leaving `mileage: 18`, `engine: 3`, `max_power: 4`, `torque: 4`, `seats: 3` missing values to be imputed strictly inside the training pipeline).
6. **Index Reset:** Reset DataFrame indices cleanly after row filtering.

---

## Key EDA Findings

- **Right-Skewed Target:** Mean selling price is `₹5,26,238` (`~₹5.26 lakh`), median is `₹4,20,000` (`₹4.20 lakh`), and maximum is `₹1,00,00,000` (`₹1.00 crore`). High-priced luxury cars represent valid market listings and were retained.
- **Top Numerical Correlations with `selling_price`:**
  - `max_power`: `r = 0.6923`
  - `torque`: `r = 0.6272`
  - `engine`: `r = 0.4429`
  - `year`: `r = 0.4274`
  - `seats`: `r = 0.1581`
  - `mileage`: `r = -0.1082`
  - `km_driven`: `r = -0.1613`
- **Categorical & Segment Patterns:**
  - **Transmission:** Automatic cars have a median price of `₹8.50 lakh` (mean `₹13.23 lakh`) compared to Manual cars at `₹4.00 lakh` (mean `₹4.52 lakh`).
  - **Fuel Type:** Diesel vehicles (`median ₹5.25 lakh`) generally command higher prices than Petrol (`median ₹3.20 lakh`), CNG (`median ₹3.28 lakh`), and LPG (`median ₹2.00 lakh`).
  - **Seller Type:** Dealer (`median ₹6.25 lakh`) and Trustmark Dealer (`median ₹6.50 lakh`) listings are priced higher than Individual sellers (`median ₹4.00 lakh`).
  - **Owner History:** Median price declines monotonically from `First Owner` (`₹5.00 lakh`) to `Fourth & Above Owner` (`₹1.85 lakh`), whereas the 5 `Test Drive Car` rows are near-new demo vehicles (`median ₹59.23 lakh`).

---

## Feature Engineering & Preprocessing

- **Brand & Model Extraction:** `brand` (31 unique manufacturers) and primary `model` token (199 unique tokens) are parsed from `name`.
- **High-Cardinality Encoding:** `brand` is one-hot encoded directly (`handle_unknown="ignore"`), whereas `model` uses `OneHotEncoder(handle_unknown="ignore", min_frequency=5)` so models appearing fewer than 5 times in the training split are grouped into an infrequent category—preserving model-level pricing signal without excessive sparsity (`171` total transformed features on the training fold).
- **Zero Data Leakage:** Data is split `80/20` (`5,376` train / `1,345` test, `random_state=42`) *before* fitting `SimpleImputer(strategy="median")` + `StandardScaler()` for numerical features and `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder` for categorical features inside a `ColumnTransformer`.

---

## Machine Learning Algorithms & Model Comparison

All models were evaluated using the identical `80/20` split and **5-fold cross-validation** on the `5,376` training rows, followed by evaluation on the held-out `1,345` test rows. Because `selling_price` is heavily right-skewed, we also evaluated `TransformedTargetRegressor(func=np.log1p, inverse_func=np.expm1)` and reversed predictions back into rupees before computing all metrics.

### Baseline & Untuned Candidate Models

| Model | Target | CV R² | CV RMSE (INR) | CV MAE (INR) | Train R² | Test R² | Test RMSE (INR) | Test MSE | Test MAE (INR) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Dummy Regressor (Mean) | Raw | -0.0005 | 514,574 | 291,478 | 0.0000 | -0.0003 | 554,133 | 307,063,188,361 | 297,203 |
| Linear Regression | Raw | 0.7561 | 252,935 | 122,710 | 0.8244 | 0.8253 | 231,599 | 53,637,978,291 | 117,819 |
| Linear Regression | Log (`log1p`) | 0.9044 | 157,800 | 77,448 | 0.9325 | 0.9215 | 155,208 | 24,089,660,914 | 77,719 |
| Ridge Regression (`alpha=0.5`) | Log (`log1p`) | 0.9015 | 159,757 | 78,085 | 0.9272 | 0.9158 | 160,738 | 25,836,840,172 | 78,722 |
| Decision Tree | Raw | 0.7870 | 233,555 | 100,749 | 0.9992 | 0.8835 | 189,116 | 35,764,783,737 | 99,171 |
| Decision Tree | Log (`log1p`) | 0.8462 | 201,000 | 98,098 | 0.9992 | 0.9028 | 172,768 | 29,848,775,365 | 97,917 |
| Random Forest (`n=200`) | Raw | 0.8839 | 173,213 | 78,967 | 0.9844 | 0.9291 | 147,572 | 21,777,597,806 | 78,708 |
| Random Forest (`n=200`) | Log (`log1p`) | 0.8860 | 170,592 | 77,479 | 0.9805 | 0.9250 | 151,770 | 23,034,006,792 | 78,210 |
| Extra Trees (`n=200`) | Raw | 0.8891 | 169,154 | 79,565 | 0.9992 | 0.8965 | 178,206 | 31,757,431,278 | 83,996 |
| Extra Trees (`n=200`) | Log (`log1p`) | 0.8902 | 167,781 | 78,312 | 0.9992 | 0.9012 | 174,173 | 30,336,285,975 | 82,533 |
| Gradient Boosting | Raw | 0.8917 | 167,469 | 85,587 | 0.9494 | 0.9351 | 141,157 | 19,925,298,503 | 83,940 |
| Gradient Boosting | Log (`log1p`) | 0.8775 | 176,903 | 81,072 | 0.9122 | 0.8961 | 178,619 | 31,904,887,335 | 86,360 |

### Hyperparameter-Tuned Ensembles (`RandomizedSearchCV` on Train Split Only)

| Model | CV R² | CV RMSE (INR) | CV MAE (INR) | Train R² | Test R² | Test RMSE (INR) | Test MSE | Test MAE (INR) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Tuned Gradient Boosting (Raw)** | **0.8973** | **161,943** | **75,048** | **0.9783** | **0.9328** | **143,599** | **20,620,672,299** | **73,942** |
| Tuned Random Forest (Raw) | 0.8845 | 172,580 | 77,585 | 0.9749 | 0.9289 | 147,759 | 21,832,681,596 | 77,031 |
| Tuned Extra Trees (Raw) | 0.8839 | 172,945 | 76,894 | 0.9894 | 0.8935 | 180,837 | 32,702,152,884 | 79,224 |

### Final Model Performance & Selection Rationale

- **Selected Model:** `Tuned Gradient Boosting (Raw)` (`n_estimators=350`, `learning_rate=0.08`, `max_depth=5`, `min_samples_leaf=5`, `subsample=1.0`), serialized to `models/best_model.joblib` (`0.28 MB`).
- **Held-Out Test Metrics:**
  - **R² Score:** `0.9328`
  - **RMSE:** `₹1,43,599`
  - **MAE:** `₹73,942`
- **Why Tuned Gradient Boosting over Log-Linear Regression?** Although `Linear Regression (Log Target)` improved dramatically over raw Linear Regression (`Test R²: 0.8253 -> 0.9215`), `Tuned Gradient Boosting (Raw)` achieved the lowest 5-fold CV MAE (`₹75,048` vs `₹77,448`), the lowest Test MAE (`₹73,942` vs `₹77,719`), higher Test R² (`0.9328` vs `0.9215`), lower Test RMSE (`₹1,43,599` vs `₹1,55,208`), and avoids exponential extrapolation errors on years beyond the dataset's `1994–2020` window.
- **Top Feature Importances:** `torque` (`0.340`), `max_power` (`0.289`), `year` (`0.211`), `km_driven` (`0.043`), and `model_infrequent_sklearn` (`0.027`).

---

## Project Structure

```text
Car-Sale-Prediction/
│
├── data/
│   └── raw/
│       └── Car details v3.csv
│
├── notebooks/
│   └── car_price_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   ├── preprocessing.py
│   ├── train.py
│   └── predict.py
│
├── models/
│   ├── best_model.joblib        (generated locally, git-ignored)
│   └── training_metrics.json
│
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Installation & Usage

### 1. Clone and Activate Virtual Environment

```powershell
git clone https://github.com/manavtarashnayak/Car-Sale-Prediction.git
cd Car-Sale-Prediction
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

### 2. Train & Evaluate Models

Runs cleaning, 5-fold CV comparison, `RandomizedSearchCV` tuning, test evaluation, and saves `models/best_model.joblib`:

```powershell
python src/train.py
```

### 3. Run Predictions

Run the built-in example prediction:

```powershell
python src/predict.py
```

Or pass custom car details via CLI:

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

### Example Prediction Output

```text
Input car details: {'name': 'Maruti Swift Dzire VDI', 'year': 2017, 'km_driven': 45000, 'fuel': 'Diesel', 'seller_type': 'Individual', 'transmission': 'Manual', 'owner': 'First Owner', 'mileage': '26.59 kmpl', 'engine': '1248 CC', 'max_power': '74 bhp', 'torque': '190Nm@ 2000rpm', 'seats': 5}
Predicted Selling Price: INR 660,033 (approx. 6.60 lakh)
```

---

## Limitations & Future Improvements

- **Temporal Drift (1994–2020 Snapshot):** Because the training data covers listings up to `2020`, post-2020 inflation and newer model launches cannot be extrapolated reliably without periodic retraining on fresh market data.
- **Unobserved Valuation Factors:** Important real-world pricing drivers—such as registration city/state, accident/service history, insurance status, tire/body condition, and fine-grained trim differences—are absent from the dataset.
- **Luxury Tail Scarcity:** Residual errors are noticeably larger above `₹30 lakh` due to fewer training samples in the luxury segment.
- **Future Work:** Incorporate newer vehicle listings, add optional FastAPI/Streamlit web UI around `src/predict.py`, and explore CatBoost/LightGBM with out-of-fold target encoding for finer variant-level trim modeling.
