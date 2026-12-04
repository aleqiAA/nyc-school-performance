import pandas as pd
import numpy as np
from scipy import stats
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

df = pd.read_csv('data/cleaned/joined_2019.csv').dropna(subset=['pct_grads'])
grad_raw = pd.read_csv('data/cleaned/graduation_2019.csv')

# Add cohort size
cohort = grad_raw[['geographic_subdivision', 'n_total_cohort']].rename(columns={'geographic_subdivision': 'dbn'})
cohort['n_total_cohort'] = pd.to_numeric(cohort['n_total_cohort'], errors='coerce')
df = df.merge(cohort, on='dbn', how='left')

print('=== FILTER STAGES ===')
print(f'Starting schools (with grad data):     {len(df)}')

df_no75 = df[~df['dbn'].str[:2].isin(['75', '79'])]
print(f'After removing districts 75/79:        {len(df_no75)}  (removed {len(df) - len(df_no75)})')

df_clean = df_no75[df_no75['n_total_cohort'] >= 30]
print(f'After removing cohort < 30:            {len(df_clean)}  (removed {len(df_no75) - len(df_clean)})')

print()
print('=== CORRELATIONS (full 465 schools) ===')
pearson_full = np.corrcoef(df['absence_rate'], df['pct_grads'])[0,1]
spearman_full = stats.spearmanr(df['absence_rate'], df['pct_grads']).statistic
print(f'Pearson r:  {pearson_full:.3f}')
print(f'Spearman r: {spearman_full:.3f}')

print()
print(f'=== CORRELATIONS (filtered: {len(df_clean)} schools) ===')
pearson_clean = np.corrcoef(df_clean['absence_rate'], df_clean['pct_grads'])[0,1]
spearman_clean = stats.spearmanr(df_clean['absence_rate'], df_clean['pct_grads']).statistic
print(f'Pearson r:  {pearson_clean:.3f}')
print(f'Spearman r: {spearman_clean:.3f}')

print()
print('=== REMOVED SCHOOLS (dist 75/79 or cohort < 30) ===')
removed = df[~df['dbn'].isin(df_clean['dbn'])][['dbn', 'absence_rate', 'pct_grads', 'n_total_cohort']]
print(removed.sort_values('absence_rate', ascending=False).head(10).to_string(index=False))

# Scatter plot
fig, ax = plt.subplots(figsize=(8, 5), facecolor='#0f1117')
ax.set_facecolor('#1c1f2e')
ax.scatter(df_clean['absence_rate'], df_clean['pct_grads'], color='#4cc9f0', alpha=0.6, s=20)
m, b = np.polyfit(df_clean['absence_rate'], df_clean['pct_grads'], 1)
x = np.linspace(df_clean['absence_rate'].min(), df_clean['absence_rate'].max(), 100)
ax.plot(x, m * x + b, color='white', linewidth=1.5)
ax.set_xlabel('Absence Rate %', color='white')
ax.set_ylabel('Graduation Rate %', color='white')
ax.set_title(f'Absence vs Graduation (n={len(df_clean)}, excl. dist 75/79, cohort≥30)\nPearson r={pearson_clean:.3f}, Spearman r={spearman_clean:.3f}', color='white')
ax.tick_params(colors='white')
ax.spines[:].set_visible(False)
plt.tight_layout()
plt.savefig('reports/absence_vs_grad_filtered.png', dpi=150, facecolor='#0f1117')
print('\nPlot saved to reports/absence_vs_grad_filtered.png')
