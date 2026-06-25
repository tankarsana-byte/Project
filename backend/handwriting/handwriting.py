import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, classification_report

from xgboost import XGBClassifier

df = pd.read_csv("handwriting_dataset.csv")


df = df.drop("ID", axis=1)

le = LabelEncoder()
df["class"] = le.fit_transform(df["class"])

X = df.drop("class", axis=1)
y = df["class"]
selector = SelectKBest(
    score_func=f_classif,
    k=100
)

X_selected = selector.fit_transform(X, y)
X_train, X_test, y_train, y_test = train_test_split(
    X_selected,
    y,
    test_size=0.2,
    stratify=y,
    random_state=42
)

model = XGBClassifier(
    n_estimators=500,
    max_depth=6,
    learning_rate=0.03,
    subsample=0.8,
    colsample_bytree=0.8,
    objective="binary:logistic",
    eval_metric="logloss",
    random_state=42
)

model.fit(X_train, y_train)


pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, pred))
print()
print(classification_report(y_test, pred))



joblib.dump(model, "handwriting_xgb.pkl")
joblib.dump(selector, "feature_selector.pkl")
joblib.dump(le, "label_encoder.pkl")

