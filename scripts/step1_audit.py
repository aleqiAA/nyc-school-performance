import pandas as pd

att = pd.read_csv('../school-data-pipeline/data/cleaned/attendance.csv')
reg = pd.read_csv('data/cleaned/regents_2019.csv')
grad = pd.read_csv('data/cleaned/graduation_2019.csv')

print('=== SOURCE COUNTS ===')
print(f'Attendance:  {len(att)} rows, {att["School DBN"].nunique()} unique schools')
print(f'Regents:     {len(reg)} rows, {reg["dbn"].nunique()} unique schools')
print(f'Graduation:  {len(grad)} rows, {grad["geographic_subdivision"].nunique()} unique schools')

print()
print('=== YEARS / COHORTS USED ===')
print(f'Attendance:  years in data: {sorted(pd.to_datetime(att["Date"]).dt.year.unique().tolist())}')
print(f'Regents:     year filter = 2019, categories: {reg["category"].unique().tolist()}')
print(f'Graduation:  cohort_year={grad["cohort_year"].unique().tolist()}, cohort={grad["cohort"].unique().tolist()}, category={grad["category"].unique().tolist()}')

print()
print('=== JOIN COUNTS ===')
att_dbn = set(att['School DBN'].unique())
reg_dbn = set(reg['dbn'].unique())
grad_dbn = set(grad['geographic_subdivision'].unique())

print(f'Attendance schools:               {len(att_dbn)}')
print(f'Regents schools:                  {len(reg_dbn)}')
print(f'Graduation schools:               {len(grad_dbn)}')
print(f'Attendance AND Regents (joined):  {len(att_dbn & reg_dbn)}')
print(f'Joined AND Graduation:            {len((att_dbn & reg_dbn) & grad_dbn)}')

print()
print('=== IN REGENTS BUT NOT IN ATTENDANCE (10 examples) ===')
no_att = reg_dbn - att_dbn
print(f'Total: {len(no_att)}')
print(sorted(list(no_att))[:10])

print()
print('=== IN ATTENDANCE BUT NOT IN REGENTS (10 examples) ===')
no_reg = att_dbn - reg_dbn
print(f'Total: {len(no_reg)}')
print(sorted(list(no_reg))[:10])

print()
print('=== IN JOINED BUT NO GRADUATION MATCH (10 examples) ===')
joined = pd.read_csv('data/cleaned/joined_2019.csv')
joined_dbn = set(joined['dbn'].unique())
no_grad = joined_dbn - grad_dbn
print(f'Total: {len(no_grad)}')
print(sorted(list(no_grad))[:10])
