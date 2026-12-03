import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv('data/cleaned/joined_2019.csv').dropna(subset=['pct_grads'])

features = ['absence_rate', 'avg_score', 'pass_rate_65', 'pass_rate_80']
X = df[features]
y = df['pct_grads']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression().fit(X_train, y_train)
rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)

for name, model in [('Linear Regression', lr), ('Random Forest', rf)]:
    preds = model.predict(X_test)
    print(f"{name}: R²={r2_score(y_test, preds):.3f}  MAE={mean_absolute_error(y_test, preds):.2f}%")

print("\nFeature Importance (Random Forest):")
for feat, imp in sorted(zip(features, rf.feature_importances_), key=lambda x: -x[1]):
    print(f"  {feat}: {imp:.3f}")
