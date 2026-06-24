import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score
import joblib

le=LabelEncoder()

df = pd.read_csv("healthy_diet_calorie_intake.csv")

df["Gender"]=le.fit_transform(df["Gender"])
df["Activity_Level"] = le.fit_transform(df["Activity_Level"])
df["Diet_Type"] = le.fit_transform(df["Diet_Type"])
df["Health_Status"] = le.fit_transform(df["Health_Status"])
print(df.info())
print(df.isnull().sum())

X=df.drop(["Person_ID","Health_Status"],axis=1)
y=df["Health_Status"]

X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
model=RandomForestClassifier()

model.fit(X_train,y_train)

predictions=model.predict(X_test)



accuracy=accuracy_score(y_test,predictions)

print(accuracy,": Accuracy")

joblib.dump(model,"health_model.pkl")