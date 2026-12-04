import pandas as pd
import numpy as np
from scipy import stats
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

# --- Load ---
df = pd.read_csv('data/cleaned/joined_2019.csv').dropna(subset=['pct_grads'])
grad_raw = pd.read_csv('data/cleaned/graduation_2019.csv')
demo = pd.read_csv('../school-data-pipeline/data/cleaned/demographics.csv')

print('Demographics columns:', demo.columns.tolist())
print('Demographics DBN sample:', demo.iloc[:3, 0].tolist())
print(f'Demographics rows: {len(demo)}')
print()

# Add cohort size and filter
cohort = grad_raw[['geographic_subdivision', 'n_total_cohort']].rename(columns={'geographic_subdivision': 'dbn'})
cohort['n_total_cohort'] = pd.to_numeric(cohort['n_total_cohort'], errors='coerce')
df = df.merge(cohort, on='dbn', how='left')
df = df[~df['dbn'].str[:2].isin(['75', '79'])]
df = df[df['n_total_cohort'] >= 30]
print(f'Filtered schools before poverty join: {len(df)}')

# Join demographics
demo_dbn_col = demo.columns[0]
demo = demo.rename(columns={demo_dbn_col: 'dbn'})
df = df.merge(demo[['dbn', 'pct_poverty', 'economic_need_index']], on='dbn', how='left')
df['pct_poverty'] = pd.to_numeric(df['pct_poverty'], errors='coerce')
df['economic_need_index'] = pd.to_numeric(df['economic_need_index'], errors='coerce')

print(f'Schools after poverty join: {len(df)}')
print(f'  with pct_poverty:         {df["pct_poverty"].notna().sum()}')
print(f'  with economic_need_index: {df["economic_need_index"].notna().sum()}')
print()

# Correlations
clean = df.dropna(subset=['pct_poverty', 'absence_rate', 'pct_grads'])
print(f'=== CORRELATIONS (n={len(clean)}) ===')
print(f'Absence    vs Grad:   Pearson={np.corrcoef(clean["absence_rate"], clean["pct_grads"])[0,1]:.3f}  Spearman={stats.spearmanr(clean["absence_rate"], clean["pct_grads"]).statistic:.3f}')
print(f'Poverty    vs Grad:   Pearson={np.corrcoef(clean["pct_poverty"], clean["pct_grads"])[0,1]:.3f}  Spearman={stats.spearmanr(clean["pct_poverty"], clean["pct_grads"]).statistic:.3f}')
print(f'Absence    vs Poverty: Pearson={np.corrcoef(clean["absence_rate"], clean["pct_poverty"])[0,1]:.3f}  Spearman={stats.spearmanr(clean["absence_rate"], clean["pct_poverty"]).statistic:.3f}')
print()

# Regression comparison
X_abs  = clean[['absence_rate']]
X_pov  = clean[['pct_poverty']]
X_both = clean[['absence_rate', 'pct_poverty']]
y = clean['pct_grads']

X_a_tr, X_a_te, y_tr, y_te = train_test_split(X_abs,  y, test_size=0.2, random_state=42)
X_p_tr, X_p_te, _,   _    = train_test_split(X_pov,  y, test_size=0.2, random_state=42)
X_b_tr, X_b_te, _,   _    = train_test_split(X_both, y, test_size=0.2, random_state=42)

lr_a = LinearRegression().fit(X_a_tr, y_tr)
lr_p = LinearRegression().fit(X_p_tr, y_tr)
lr_b = LinearRegression().fit(X_b_tr, y_tr)

print('=== REGRESSION: TEST R² ===')
print(f'grad ~ absence:           R²={r2_score(y_te, lr_a.predict(X_a_te)):.3f}  MAE={mean_absolute_error(y_te, lr_a.predict(X_a_te)):.2f}%')
print(f'grad ~ poverty:           R²={r2_score(y_te, lr_p.predict(X_p_te)):.3f}  MAE={mean_absolute_error(y_te, lr_p.predict(X_p_te)):.2f}%')
print(f'grad ~ absence + poverty: R²={r2_score(y_te, lr_b.predict(X_b_te)):.3f}  MAE={mean_absolute_error(y_te, lr_b.predict(X_b_te)):.2f}%')
print()
print('Coefficients (absence + poverty model):')
for name, coef in zip(['absence_rate', 'pct_poverty'], lr_b.coef_):
    print(f'  {name}: {coef:.3f}')
