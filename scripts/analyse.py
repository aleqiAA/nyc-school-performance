import pandas as pd
import os

regents = pd.read_csv('data/cleaned/regents_2019.csv')
grad = pd.read_csv('data/cleaned/graduation_2019.csv')

os.makedirs('reports', exist_ok=True)

# Borough from first 2 chars of DBN (e.g. 01=Manhattan, 02=Manhattan, 07=Bronx...)
borough_map = {'01': 'Manhattan', '02': 'Manhattan', '03': 'Manhattan', '04': 'Manhattan',
               '05': 'Manhattan', '06': 'Manhattan', '07': 'Bronx', '08': 'Bronx',
               '09': 'Bronx', '10': 'Bronx', '11': 'Bronx', '12': 'Bronx',
               '13': 'Brooklyn', '14': 'Brooklyn', '15': 'Brooklyn', '16': 'Brooklyn',
               '17': 'Brooklyn', '18': 'Brooklyn', '19': 'Brooklyn', '20': 'Brooklyn',
               '21': 'Brooklyn', '22': 'Brooklyn', '23': 'Brooklyn', '32': 'Brooklyn',
               '24': 'Queens', '25': 'Queens', '26': 'Queens', '27': 'Queens',
               '28': 'Queens', '29': 'Queens', '30': 'Queens', '31': 'Queens',
               '75': 'Citywide', '79': 'Citywide'}

regents['borough'] = regents['dbn'].str[:2].map(borough_map)
grad['borough'] = grad['geographic_subdivision'].str[:2].map(borough_map)

# 1. Mean score by exam
by_exam = (regents.groupby('regents_exam')['mean_score']
           .mean().round(1).sort_values(ascending=False)
           .reset_index().rename(columns={'mean_score': 'avg_mean_score'}))

# 2. Pass rate (>=65) by borough
by_borough = (regents.groupby('borough')[['percent_scoring_65_or_above', 'percent_scoring_80_or_above']]
              .mean().round(1).sort_values('percent_scoring_65_or_above', ascending=False)
              .reset_index())

# 3. Top 20 schools by mean score
top_schools = (regents.groupby(['dbn', 'school_name'])['mean_score']
               .mean().round(1).sort_values(ascending=False)
               .head(20).reset_index())

# 4. Graduation rate by borough
grad_by_borough = (grad.groupby('borough')['pct_grads']
                   .mean().round(1).sort_values(ascending=False)
                   .reset_index())

# 5. Schools with low grad rate (<60%)
low_grad = (grad[grad['pct_grads'] < 60][['geographic_subdivision', 'school_name', 'pct_grads', 'pct_dropout']]
            .sort_values('pct_grads'))

by_exam.to_csv('reports/regents_by_exam.csv', index=False)
by_borough.to_csv('reports/regents_by_borough.csv', index=False)
top_schools.to_csv('reports/top_schools_regents.csv', index=False)
grad_by_borough.to_csv('reports/grad_by_borough.csv', index=False)
low_grad.to_csv('reports/low_graduation_schools.csv', index=False)

print("=== Regents: Avg Score by Exam ===")
print(by_exam.to_string(index=False))
print("\n=== Regents: Pass Rate by Borough ===")
print(by_borough.to_string(index=False))
print("\n=== Graduation Rate by Borough ===")
print(grad_by_borough.to_string(index=False))
print(f"\nSchools with grad rate <60%: {len(low_grad)}")
print("\nReports saved to reports/")
