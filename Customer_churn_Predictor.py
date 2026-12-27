import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import randomforestclassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.preprocessing import pipeline, StandardScaler

data={"monthly_spending":[29.85,56.95,np.nan,42.30,70.70,99.65],
    "support_calls":[0,1,0,2,3,4],
    "months_active":[1,2,3,4,5,6],
    "churn":[0,0,0,1,1,1]}
df=pd.DataFrame(data)
df=df["monthly_spending"].fillna(df["monthly_spending"].mean())
X=df[["monthly_spending","support_calls","months_active"]]
Y=df[["churn"]]

X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

scler=StandardScaler
X_train_scaled=scler.fit_transform(X_train)
x_test_scaled=scler.transform(X_test)

class churnFactory:
    def __init__(self,n_estimators=100,random_state=42):
        self.model=randomforestclassifier(n_estimators=n_estimators,random_state=random_state)  
        def fit(self,X_train,Y_train):
            self.model.fit(X_train,Y_train)
    def evaluate(self,X_test,Y_test):
        Y_pred=self.model.predict(X_test)
        accuracy=accuracy_score(Y_test,Y_pred)
        report=classification_report(Y_test,Y_pred)
        return accuracy,report
    def predict(self,X_new):
        return self.model.predict(X_new)
    def save_model(self,filename):
        import joblib
        joblib.dump(self.model,filename)

factory=churnFactory(n_estimators=100,random_state=42)
factory.fit(X_train_scaled,Y_train)
accuracy, report = factory.evaluate(X_test,Y_test)

new_data = {"monthly_spending":[45.00, 80.00],
    "support_calls":[1, 3],
    "months_active":[2, 5]}

pred,probs=factory.predict(pd.DataFrame(new_data))

print("Accuracy:", accuracy)
print("Classification Report:\n", report)

factory.save_model("churn_model.pkl")
print("Model saved as churn_model.pkl")


