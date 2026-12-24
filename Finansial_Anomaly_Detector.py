import numpy as np
import pandas as pd

raw_data = {"Transaction_ID": [1, 2, 3, 4, 5, 6, 7],
    "amount": [48.0, 52.0, np.nan, 50.0, 50.0, 49.0, 51.0]}
df=pd.DataFrame(raw_data)
df=df.set_index("Transaction_ID")
df=df.drop_duplicates()

df["amount"]=df["amount"].fillna(df["amount"].mean())
print(df)

class FinancialAnomalyDetector:
    def __init__(self, sigma_multi=2):
        self.sigma_multi = sigma_multi
        self.mean = None
        self.std = None

    def fit(self, x):
        self.mean = np.mean(x)
        self.std = np.std(x)

    def predict(self, x):
        z_scores = (x - self.mean) / self.std
        anomalies = np.abs(z_scores) >= self.sigma_multi
        return anomalies


x=df["amount"].to_numpy()
detector = FinancialAnomalyDetector(sigma_multi=2)
detector.fit(x)
print("Mean:", detector.mean)
print("Standard Deviation:", detector.std)
anomalies = detector.predict(x)
print("Anomalies detected:", anomalies)

new_data = {"Transaction_ID": [8, 9, 10],
    "amount": [55.0, 47.0, 60.0]}
new_df = pd.DataFrame(new_data)
new_df = new_df.set_index("Transaction_ID")
anomalies_new = detector.predict(new_df["amount"].to_numpy())
print("Anomalies detected in new data:", anomalies_new)