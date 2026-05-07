import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import joblib

df = pd.read_csv("dataset.csv")

X = df[["bmkg_rain", "mangsa_prob", "bio_delta"]]
y = df["rain_actual"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(n_estimators=200)
model.fit(X_train, y_train)

joblib.dump(model, "model.pkl")

print("Model berhasil disimpan!")