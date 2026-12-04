# NYC School Performance Pipeline

## 🚀 Live Dashboard
**[https://nyc-school-performance-hobnaltldhbda8bbq9pmyv.streamlit.app/](https://nyc-school-performance-hobnaltldhbda8bbq9pmyv.streamlit.app/)**

A data pipeline analysing student academic performance across NYC high schools — Regents exam scores and graduation rates by school, joined with attendance data from the companion project.

## Companion Project
Built as a follow-up to [NYC School Attendance Pipeline](https://github.com/aleqiAA/school-data-pipeline), connecting absence rates to academic outcomes.

## Data Sources
- **NYC Regents Exam Results 2014–2019** — [NYC Open Data](https://data.cityofnewyork.us/Education/2014-15-2018-19-NYC-Regents-Exam-Results-Public/ikqj-pyhc), downloaded 2026-12-03, public domain
- **NYC Graduation Outcomes 2012–2019** — [NYC Open Data](https://data.cityofnewyork.us/Education/Graduation-Outcomes-Classes-of-2010-2019-School-Le/qk7d-gecv), downloaded 2026-12-03, public domain
- **NYC School Attendance 2018–2019** — via [NYC School Attendance Pipeline](https://github.com/aleqiAA/school-data-pipeline), NYC Open Data, public domain
- **NYC School Demographics 2018–2019** — via [NYC School Attendance Pipeline](https://github.com/aleqiAA/school-data-pipeline), NYC Open Data, public domain

## Project Phases
- ✅ Phase 1: Data ingestion and cleaning (ETL)
- ✅ Phase 2: SQL analytics — scores by exam, school, borough
- ✅ Phase 3: Join with attendance data — Pearson r=-0.835, Spearman r=-0.714 (456 schools, excl. districts 75/79, cohort≥30)
- ✅ Phase 4: Machine learning — single-variable LR test R²=0.681, Random Forest test R²=0.697 (held-out 20%)
- ✅ Phase 5: Streamlit dashboard

## Key Findings
All findings are school-level correlations. They describe patterns across schools and do not imply causation or predict outcomes for individual students.

- At school level, absence rate is strongly negatively correlated with graduation rate (Pearson r=-0.835, Spearman r=-0.714, n=456 high schools)
- A single-variable linear regression of graduation rate on absence rate achieves test R²=0.681 on held-out data. A Random Forest with four features reaches R²=0.697 — a marginal improvement
- Poverty rate (school level) correlates weakly with graduation rate (Pearson r=-0.257) and adding it to the absence model raises R² by only 0.002
- Regents exam scores correlate with graduation rate (r≈0.35) but are partially collinear with absence rate (r≈-0.50), which explains their low feature importance in the model
- Queens leads both Regents pass rates and graduation rates across boroughs

## Limitations
- All analysis is at school level. School-level correlations do not necessarily hold for individual students (ecological fallacy)
- Absence data covers 2018–19; graduation cohort entered in 2015–16 and graduated June 2019. The datasets are aligned by school but not by individual student
- Regents exam features are averages across all exams and ELL categories per school, which introduces noise and reduces comparability across schools
- 242 schools with Regents data had no 4-year June graduation record and were excluded — many are alternative or transfer schools with non-standard graduation tracks
- No causal claims are made. Absence rate and graduation rate likely share common causes at school level

## Folder Structure
```
data/raw/        ← original files, never edited
data/cleaned/    ← cleaned and joined files
scripts/         ← Python scripts
reports/         ← output plots
```

## How to Run
```
pip install -r requirements.txt
python scripts/clean.py        # generates data/cleaned/regents_2019.csv and graduation_2019.csv
python scripts/join.py         # requires attendance data at ../school-data-pipeline/data/cleaned/attendance.csv
python scripts/analyse.py      # Phase 2 analytics, saves to reports/
python scripts/model.py        # Phase 4 ML
streamlit run scripts/streamlit_app.py
```
