import pandas as pd

# --- Load ---
attendance = pd.read_csv('../school-data-pipeline/data/cleaned/attendance.csv')
regents = pd.read_csv('data/cleaned/regents_2019.csv')
grad = pd.read_csv('data/cleaned/graduation_2019.csv')

# --- Aggregate attendance to school level ---
absence = (attendance.groupby('School DBN')
           .apply(lambda x: (x['Absent'].sum() / x['Enrolled'].sum() * 100).round(2))
           .reset_index()
           .rename(columns={'School DBN': 'dbn', 0: 'absence_rate'}))

# --- Regents: avg mean score and pass rate per school ---
regents_agg = (regents.groupby('dbn')
               .agg(avg_score=('mean_score', 'mean'),
                    pass_rate_65=('percent_scoring_65_or_above', 'mean'),
                    pass_rate_80=('percent_scoring_80_or_above', 'mean'))
               .round(1).reset_index())

# --- Graduation: just need dbn and pct_grads ---
grad_agg = grad[['geographic_subdivision', 'pct_grads', 'pct_dropout']].rename(
    columns={'geographic_subdivision': 'dbn'})

# --- Join ---
df = absence.merge(regents_agg, on='dbn', how='inner')
df = df.merge(grad_agg, on='dbn', how='left')

df.to_csv('data/cleaned/joined_2019.csv', index=False)
print(f"Joined dataset: {len(df)} schools")
print(f"  With graduation data: {df['pct_grads'].notna().sum()}")
print(df[['dbn', 'absence_rate', 'avg_score', 'pass_rate_65', 'pct_grads']].head(10).to_string(index=False))
