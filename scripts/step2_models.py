import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import r2_score, mean_absolute_error

df = pd.read_csv('data/cleaned/joined_2019.csv').dropna(subset=['pct_grads', 'absence_rate', 'avg_score', 'pass_rate_65', 'pass_rate_80'])

X_single = df[['absence_rate']]
X_multi  = df[['absence_rate', 'avg_score', 'pass_rate_65', 'pass_rate_80']]
y = df['pct_grads']

X_s_train, X_s_test, y_train, y_test = train_test_split(X_single, y, test_size=0.2, random_state=42)
X_m_train, X_m_test, _, _            = train_test_split(X_multi,  y, test_size=0.2, random_state=42)

lr1 = LinearRegression().fit(X_s_train, y_train)
lr4 = LinearRegression().fit(X_m_train, y_train)
rf  = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_m_train, y_train)

print('=== TEST SET RESULTS ===')
print(f'LR  (absence only):   R²={r2_score(y_test, lr1.predict(X_s_test)):.3f}  MAE={mean_absolute_error(y_test, lr1.predict(X_s_test)):.2f}%')
print(f'LR  (4 features):     R²={r2_score(y_test, lr4.predict(X_m_test)):.3f}  MAE={mean_absolute_error(y_test, lr4.predict(X_m_test)):.2f}%')
print(f'RF  (4 features):     R²={r2_score(y_test, rf.predict(X_m_test)):.3f}  MAE={mean_absolute_error(y_test, rf.predict(X_m_test)):.2f}%')

print()
print('=== 5-FOLD CROSS-VALIDATION (R²) ===')
cv_lr1 = cross_val_score(LinearRegression(), X_single, y, cv=5, scoring='r2')
cv_lr4 = cross_val_score(LinearRegression(), X_multi,  y, cv=5, scoring='r2')
cv_rf  = cross_val_score(RandomForestRegressor(n_estimators=100, random_state=42), X_multi, y, cv=5, scoring='r2')

print(f'LR  (absence only):   mean={cv_lr1.mean():.3f}  std={cv_lr1.std():.3f}  folds={np.round(cv_lr1,3).tolist()}')
print(f'LR  (4 features):     mean={cv_lr4.mean():.3f}  std={cv_lr4.std():.3f}  folds={np.round(cv_lr4,3).tolist()}')
print(f'RF  (4 features):     mean={cv_rf.mean():.3f}  std={cv_rf.std():.3f}  folds={np.round(cv_rf,3).tolist()}')

print()
print(f'n schools in analysis: {len(df)}')
print(f'Pearson r (absence vs grad): {np.corrcoef(df["absence_rate"], df["pct_grads"])[0,1]:.3f}')
print(f'r² implied by Pearson:       {np.corrcoef(df["absence_rate"], df["pct_grads"])[0,1]**2:.3f}')
