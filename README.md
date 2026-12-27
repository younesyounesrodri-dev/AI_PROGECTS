

# End-to-End Data & Machine Learning Pipelines

Applied data engineering and machine learning pipelines built in **Python**, **Pandas**, **NumPy**, and **Scikit-Learn**—bridging raw tabular data processing with predictive modeling and risk scoring.

## Projects Included

### 1. Pandas-to-SVD Linear Regression Pipeline (`Pandas_to_ML_pipeline.py`)
- **Data Structuring & Extraction:** Organizes raw tabular records using `Pandas DataFrames` and converts feature/target columns into vectorized `NumPy` arrays.
- **Object-Oriented Predictive Engine (`salarymodelSVD`):** Encapsulates training (`fit`) and inference (`predict`) workflows using the Moore-Penrose Pseudoinverse ($\theta = X^+ y$) to predict continuous values on unseen real-world inputs.

### 2. Financial Anomaly & Fraud Detection Engine (`Financial_Anomaly_Detector.py`)
- **Automated Data Hygiene (`Pandas`):** Cleans raw transaction logs by sorting indices (`sort_index`), removing duplicate records (`drop_duplicates`), and imputing missing entries (`fillna`).
- **Adversarial Threshold Engine (`NumPy` + `OOP`):** Implements a stateful Z-Score detector (`FinancialAnomalyDetector`) enforcing a strict $2\sigma$ boundary condition ($|x - \mu| \ge 2\sigma$) to flag subtle financial tampering on unseen transactions.

### 3. Customer Churn & Revenue Risk Predictor (`Customer_churn_Predictor.py`)
- **Preprocessing & Feature Scaling:** Cleans customer billing logs with `Pandas` and standardizes features via `StandardScaler` (`train_test_split`).
- **Object-Oriented Ensemble Factory (`ChurnFactory`):** Trains a `RandomForestClassifier` to predict customer churn and evaluates performance metrics (`Accuracy`, `Precision`, `Recall`, `F1-Score`).

## Tech Stack
- **Language:** Python 3
- **Machine Learning:** Scikit-Learn (`RandomForest`, `StandardScaler`, `Metrics`)
- **Data Manipulation:** Pandas
- **Numerical Computing:** NumPy (`numpy.linalg`)

