import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix
import joblib

df = pd.read_csv("sign_data.csv")
X = df.drop(columns=["label"]).values
y = df["label"].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

model = make_pipeline(StandardScaler(), SVC(kernel="rbf", probability=True))
model.fit(X_train, y_train)

pred = model.predict(X_test)
print("Accuracy:", model.score(X_test, y_test))
print(classification_report(y_test, pred))
print("Confusion matrix:\n", confusion_matrix(y_test, pred))

joblib.dump(model, "digit_model.joblib")
print("Saved digit_model.joblib")