import pandas as pd
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn. metrics import accuracy_score,f1_score


data={
    "annual_income":[50000,60000,55000,70000,80000,75000],
    "debt_ratio":[0.2,0.3,0.25,0.4,0.5,0.35],
    "employment_status":["employed","unemployed","employed","employed","unemployed","employed"],
    "defaulted":[0,1,0,0,1,0]
}
df=pd.DataFrame(data)

X=df[["annual_income","debt_ratio","employment_status"]]
Y=df["defalted"]

X_train, X_test, Y_train, Y_test = train_test_split(X,Y,test_size=0.2,random_state=42)

numeric_features=["annual_income","debt_ratio"]
categorical_features=["employment_status"]

preprocessor=ColumnTransformer(
    transformers=[
        ("num",StandardScaler(),numeric_features),
        ("cat",OneHotEncoder(),categorical_features)
    ]
)


class creditRiskModel:
    def __init__(self):
        base_pipeline=Pipeline(steps=[
            ("preprocessor",preprocessor),
            ("classifier",GradientBoostingClassifier())
        ])
        params={
            "classifier__n_estimators":[50,100,150],
            "classifier__learning_rate":[0.01,0.1,0.2],
            "classifier__max_depth":[3,5,7]
        }
        self.search=GridSearchCV(base_pipeline,param_grid=params,cv=5,scoring="accuracy")
        self.best_model=None

    def train_and_optimize(self,X_train,Y_train):
        self.search.fit(X_train,Y_train)
        self.best_model=self.search.best_estimator_

    def evaluate(self,X_test,Y_test):
        Y_pred=self.best_model.predict(X_test)
        accuracy=accuracy_score(Y_test,Y_pred)
        f1=f1_score(Y_test,Y_pred)
        return accuracy,f1
    def predict(self,X_new):
        return self.best_model.predict(X_new)
    def save_model(self,filename):
        joblib.dump(self.best_model,filename)
        joblib.dump(self.search.best_params_,filename+"_params.pkl")

model=creditRiskModel()
model.train_and_optimize(X_train, Y_train)
print("Best Parameters:",model.search.best_params_)

report=model.evaluate(X_test,Y_test)
print("Accuracy:",report[0])
print("F1 Score:",report[1])

new_data={
    "annual_income":[65000,72000],
    "debt_ratio":[0.3,0.4],
    "employment_status":["employed","unemployed"]
}
new_df=pd.DataFrame(new_data)
predictions=model.predict(new_df)
print("Predictions:",predictions)