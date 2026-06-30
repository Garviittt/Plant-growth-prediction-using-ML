import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings("ignore")

FILE = "your_data.xlsx"          # ← change to your actual filename
SHEET = 0
df = pd.read_excel(FILE, sheet_name=SHEET)
print("Loaded:", df.shape[0], "rows ×", df.shape[1], "columns")
print(df.head(3))

FEATURE_COLS = [
    "Day",
    "Seed density",
    "Seed soaking time",
    "Biofertilizer innoculation",
    "Cocopeat",
    "Harvest time",
    "Blackout duration",
    "Nutrient EC",
    "nutrient spray start day",
    "media thickness",
]

TARGET_WEIGHT = "weight"   # column name for fresh weight
TARGET_HEIGHT = "height"   # column name for shoot height

cols_needed = FEATURE_COLS + [TARGET_WEIGHT, TARGET_HEIGHT]
df = df[cols_needed].dropna(subset=[TARGET_WEIGHT, TARGET_HEIGHT])

# Fill missing features with column median
df[FEATURE_COLS] = df[FEATURE_COLS].apply(lambda c: c.fillna(c.median()))

print(f"\nClean dataset: {df.shape[0]} rows")

X = df[FEATURE_COLS].values
y_w = df[TARGET_WEIGHT].values
y_h = df[TARGET_HEIGHT].values

X_train, X_test, yw_train, yw_test, yh_train, yh_test = train_test_split(
    X, y_w, y_h, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s  = scaler.transform(X_test)

model_w = LinearRegression().fit(X_train_s, yw_train)
model_h = LinearRegression().fit(X_train_s, yh_train)

def report(name, y_true, y_pred):
    r2   = r2_score(y_true, y_pred)
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    print(f"\n{'─'*40}")
    print(f"  {name}")
    print(f"  R²   : {r2:.3f}")
    print(f"  MAE  : {mae:.3f}")
    print(f"  RMSE : {rmse:.3f}")

report("WEIGHT prediction", yw_test, model_w.predict(X_test_s))
report("HEIGHT prediction", yh_test, model_h.predict(X_test_s))

print("\n\nFeature Coefficients (standardised)")
print(f"{'Feature':<30} {'→ Weight':>10}  {'→ Height':>10}")
print("─" * 55)
for feat, cw, ch in zip(FEATURE_COLS, model_w.coef_, model_h.coef_):
    print(f"{feat:<30} {cw:>+10.3f}  {ch:>+10.3f}")

print("\n\n── Predict for a new sample ──")

new_sample = {
    "Day": 10,
    "Seed density": 15,
    "Seed soaking time": 8,
    "Biofertilizer innoculation": 1,
    "Cocopeat": 50,
    "Harvest time": 12,
    "Blackout duration": 3,
    "Nutrient EC": 1.5,
    "nutrient spray start day": 4,
    "media thickness": 5,
}

new_X = np.array([[new_sample[f] for f in FEATURE_COLS]])
new_X_s = scaler.transform(new_X)

pred_w = model_w.predict(new_X_s)[0]
pred_h = model_h.predict(new_X_s)[0]

print(f"  Predicted Weight : {pred_w:.2f} g")
print(f"  Predicted Height : {pred_h:.2f} cm")