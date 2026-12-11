# AI305 – Saudi Arabia Used Cars: Price Prediction & Classification

Course project for **AI305 – Introduction to Machine Learning (Fall 2026)**.
Dataset: *Saudi Arabia Used Cars* (8,248 ads collected from syarah.com) –
Kaggle `turkibintalib/saudi-arabia-used-cars-dataset`.

## Group members

| Name | Student ID | Main work |
|---|---|---|
| Mohamed Ouellabi | 4413332 | Task 1 (data study, cleaning, split) and Task 4 (Flask app, Docker) |
| Mohammed Jalal | 4412178 | Task 2 (price regression) |
| Anas Abdulkader | 4410171 | Task 3 (classification) |

Lab instructor: Dr. Feras

| Task | What it does | Where |
|---|---|---|
| 1 – Data Exploration | structure, statistics, balance, correlations, effect on price, categorical targets, data issues, train/test split | `notebooks/01_EDA.ipynb` |
| 2 – Regression | predict **Price** with Linear Regression, Decision Tree, Random Forest, SVR, MLP + GridSearchCV | `notebooks/02_Regression.ipynb` |
| 3 – Classification | predict **Gear_Type** and **Options** with Logistic Regression, Decision Tree, Random Forest, SVM, MLP + GridSearchCV | `notebooks/03_Classification.ipynb` |
| 4 – Deployment | Flask API with two routes, Dockerfile, requirements.txt | `app/`, `Dockerfile`, `requirements.txt` |

## Results (test set, never used for training or tuning)

**Task 2 – Price regression** (inputs: Make, Type, Year, Engine_Size, Mileage, Options)

| Model | R² | MAE (SAR) | RMSE (SAR) | MAPE |
|---|---|---|---|---|
| **SVR** | 0.826 | 12,530 | 33,112 | 16.8% |
| MLP | 0.819 | 13,055 | 33,767 | 18.4% |
| Random Forest | 0.802 | 15,443 | 35,299 | 24.4% |
| Linear Regression | 0.754 | 17,123 | 39,370 | 24.8% |
| Decision Tree | 0.710 | 20,028 | 42,762 | 30.7% |

**Task 3 – Classification** (macro F1 / accuracy)

| Model | Gear_Type | Options |
|---|---|---|
| Logistic Regression | 0.859 / 0.925 | 0.545 / 0.555 |
| Decision Tree | 0.833 / 0.915 | 0.513 / 0.520 |
| **Random Forest** | 0.890 / 0.947 | 0.566 / 0.572 |
| SVM | 0.869 / 0.935 | 0.558 / 0.567 |
| MLP | 0.885 / 0.943 | 0.538 / 0.553 |

Best models (chosen by cross-validation): **SVR** for price, **Random Forest** for Gear_Type and Options. They are saved in `models/` and served by the API.

## Repository structure
```
├── app/
│   └── app.py                    Flask API (2 prediction routes)
├── data/raw/                     dataset copy (used only if kagglehub cannot download it)
├── models/                       final trained models (.joblib) + info files (.json)
├── notebooks/                    01_EDA, 02_Regression, 03_Classification (with outputs)
├── reports/
│   ├── figures/                  all plots used in the report and presentation
│   └── results/                  all result tables (.csv), API test output and logs
├── scripts/test_api.py           calls and tests the two endpoints
├── src/
│   ├── data_utils.py             loading, rule-based cleaning, train/test split
│   └── model_utils.py            preprocessing pipeline, metrics, association measures
├── Dockerfile
├── requirements.txt              packages for the API / Docker image
└── requirements-dev.txt          extra packages for the notebooks
```

## 1. Run the notebooks
```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
jupyter notebook notebooks/
```
The data is downloaded with `kagglehub.dataset_download("turkibintalib/saudi-arabia-used-cars-dataset")`.
If Kaggle is not reachable, the copy in `data/raw/` is used. Run the notebooks in order (01 → 02 → 03);
02 and 03 save the best models into `models/`. All random steps use `random_state = 42`.

## 2. Run the API without Docker
```bash
pip install -r requirements.txt
python app/app.py                      # development server on http://localhost:5000
python scripts/test_api.py             # in a second terminal
```

## 3. Run the API with Docker
```bash
docker build -t car-price-api .
docker run -d --name car-api -p 5000:5000 car-price-api
python scripts/test_api.py             # or the curl commands below
docker logs car-api                    # show the container's logs (add -f to follow them live)
docker stop car-api && docker rm car-api
```

## 4. Endpoints
**`POST /predict/price`** – best regression model → price in SAR
```bash
curl -X POST http://localhost:5000/predict/price -H "Content-Type: application/json" \
  -d '{"Make":"Toyota","Type":"Camry","Year":2018,"Engine_Size":2.5,"Mileage":120000,"Options":"Semi Full"}'
```

**`POST /predict/class`** – best classification model → `Gear_Type` (default) or `Options`
```bash
curl -X POST http://localhost:5000/predict/class -H "Content-Type: application/json" \
  -d '{"target":"Gear_Type","Make":"Toyota","Type":"Hilux","Year":2012,"Engine_Size":2.7,"Mileage":310000,"Price":38000}'
```
Send one car as a JSON object, or several as `{"cars": [ {...}, {...} ]}`. Missing fields are imputed by the
pipeline (same rules as in training) and reported in `warnings`. `GET /` lists the inputs each model expects.

## Main decisions (details in the report)
- **Price = 0:** 2,586 ads have no price (the seller wrote *Negotiable*) and 96 have a value below 5,000 SAR
  (a monthly installment, not a car price). They are **not** used to train the price models – the true price is
  unknown, and teaching the model that a car costs 0 SAR would be wrong. In classification they are kept and
  their price is treated as missing.
- **Fixed cleaning rules (before the split):** 69 re-posted ads removed; mileage written in thousands
  (< 1,000 km on a car from 2019 or older) multiplied by 1,000; mileage above 1,000,000 km set to missing.
- **No data leakage:** train/test split first; imputation, scaling and one-hot encoding are inside a scikit-learn
  `Pipeline`, so they are fitted on training data only (also inside every cross-validation fold).
- **Model selection:** each model is tuned with `GridSearchCV` (5-fold CV on the training set); the best model is
  chosen by its cross-validation score; the test set is used once, for the final evaluation.

## Academic integrity
All code in this repository was written for this project. No code from Kaggle notebooks or GitHub repositories
analysing this dataset was used. External resources are listed in the report's References section.
