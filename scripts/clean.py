import pandas as pd

# --- Regents ---
regents = pd.read_csv('data/raw/2014-15_-_2018-19_NYC_Regents_Exam_-_Public_20261203.csv', low_memory=False)
regents.columns = regents.columns.str.strip().str.lower().str.replace(' ', '_')
regents = regents.rename(columns={'school_dbn': 'dbn', 'unnamed_column': 'row_id'})

# Filter to 2018-2019 and All Students category only
regents['year'] = pd.to_numeric(regents['year'].astype(str).str.replace(',', ''), errors='coerce')
regents = regents[regents['year'] == 2019]

# Clean numeric columns
for col in ['mean_score', 'percent_scoring_65_or_above', 'percent_scoring_80_or_above', 'total_tested']:
    regents[col] = pd.to_numeric(regents[col].astype(str).str.replace(',', ''), errors='coerce')

regents = regents.dropna(subset=['dbn', 'mean_score'])
regents.to_csv('data/cleaned/regents_2019.csv', index=False)
print(f'Regents cleaned: {len(regents)} rows, {regents["dbn"].nunique()} schools')

# --- Graduation ---
grad = pd.read_csv('data/raw/Graduation_results_for_Cohorts_2012_to_2019_(Classes_of_2016_to_2023)_20261203.csv', low_memory=False)
grad.columns = grad.columns.str.strip().str.lower().str.replace(' ', '_').str.replace('#', 'n').str.replace('%', 'pct')

# Filter to school level, 2019 cohort, All Students
grad = grad[(grad['report_category'] == 'School') & 
            (grad['cohort_year'] == 2019) &
            (grad['category'] == 'All Students') &
            (grad['cohort'] == '4 year June')]

for col in ['pct_grads', 'pct_dropout']:
    grad[col] = pd.to_numeric(grad[col], errors='coerce')

grad = grad.dropna(subset=['pct_grads'])
grad.to_csv('data/cleaned/graduation_2019.csv', index=False)
print(f'Graduation cleaned: {len(grad)} rows, {grad["school_name"].nunique()} schools')
