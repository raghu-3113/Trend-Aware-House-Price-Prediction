import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score

data = pd.read_csv("data/housing.csv")

data["house_age"] = 2025 - data["year_built"]

FEATURES = [
    "area",
    "bedrooms",
    "bathrooms",
    "house_age",
    "location_score",
    "amenities_count",
    "distance_city_center",
    "demand_index"
]

X = data[FEATURES]
y = data["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = RandomForestRegressor(
    n_estimators=300,
    random_state=42
)

model.fit(X_train, y_train)

y_pred = model.predict(X_test)
print("R2 Score:", round(r2_score(y_test, y_pred), 3))

joblib.dump(model, "models/model.pkl")
print("Model saved successfully")
