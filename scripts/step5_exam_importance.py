import pandas as pd
import numpy as np
from scipy import stats
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score
from sklearn.inspection import permutation_importance

df = pd.read_csv('data/cleaned/joined_2019.csv').dropna(subset=['pct_grads'])
reg = pd.read_csv('data/cleaned/regents_2019.csv')
grad_raw = pd.read_csv('data/cleaned/graduation_2019.csv')

# Apply same filters as step 3
cohort = grad_raw[['geographic_subdivision', 'n_total_cohort']].rename(columns={'geographic_subdivision': 'dbn'})
cohort['n_total_cohort'] = pd.to_numeric(cohort['n_total_cohort'], errors='coerce')
df = df.merge(cohort, on='dbn', how='left')
df = df[~df['dbn'].str[:2].isin(['75', '79'])]
df = df[df['n_total_cohort'] >= 30]

# --- How regents features were built ---
print('=== HOW REGENTS FEATURES WERE BUILT ===')
print(f'Regents categories in data: {reg["category"].unique().tolist()}')
print(f'Regents rows per school (sample 01M292):')
sample = reg[reg['dbn'] == '01M292'][['dbn', 'regents_exam', 'category', 'mean_score', 'percent_scoring_65_or_above']]
print(sample.to_string(index=False))
print()
print('avg_score = mean of mean_score across ALL exams AND ALL categories per school')
print('pass_rate_65 = mean of percent_scoring_65_or_above across ALL exams AND ALL categories per school')
print()

# --- Missing values ---
features = ['absence_rate', 'avg_score', 'pass_rate_65', 'pass_rate_80', 'pct_grads']
print('=== MISSING VALUES (filtered 456 schools) ===')
for col in features:
    print(f'  {col}: {df[col].isna().sum()} missing')
print()

# --- Correlations with grad rate ---
clean = df.dropna(subset=features)
print(f'=== CORRELATIONS WITH GRADUATION RATE (n={len(clean)}) ===')
for feat in ['absence_rate', 'avg_score', 'pass_rate_65', 'pass_rate_80']:
    p = np.corrcoef(clean[feat], clean['pct_grads'])[0,1]
    s = stats.spearmanr(clean[feat], clean['pct_grads']).statistic
    print(f'  {feat:20s}: Pearson={p:.3f}  Spearman={s:.3f}')
print()

# --- Correlation between absence and exam scores ---
print('=== CORRELATIONS BETWEEN ABSENCE AND EXAM FEATURES ===')
for feat in ['avg_score', 'pass_rate_65', 'pass_rate_80']:
    p = np.corrcoef(clean['absence_rate'], clean[feat])[0,1]
    print(f'  absence vs {feat:20s}: Pearson={p:.3f}')
print()

# --- Permutation importance ---
X = clean[['absence_rate', 'avg_score', 'pass_rate_65', 'pass_rate_80']]
y = clean['pct_grads']
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X_train, y_train)
print(f'RF test R²: {r2_score(y_test, rf.predict(X_test)):.3f}')
print()

perm = permutation_importance(rf, X_test, y_test, n_repeats=30, random_state=42)
print('=== PERMUTATION IMPORTANCE (test set) ===')
for feat, mean, std in sorted(zip(X.columns, perm.importances_mean, perm.importances_std), key=lambda x: -x[1]):
    print(f'  {feat:20s}: mean={mean:.3f}  std={std:.3f}')
print()

print('=== BUILT-IN (impurity) IMPORTANCE ===')
for feat, imp in sorted(zip(X.columns, rf.feature_importances_), key=lambda x: -x[1]):
    print(f'  {feat:20s}: {imp:.3f}')
