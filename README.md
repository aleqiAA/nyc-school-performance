# NYC School Performance Pipeline

## 🚀 Live Dashboard
**[https://nyc-school-performance-hobnaltldhbda8bbq9pmyv.streamlit.app/](https://nyc-school-performance-hobnaltldhbda8bbq9pmyv.streamlit.app/)**

A data pipeline analysing student academic performance across NYC schools — Regents exam scores and graduation rates by school and demographic group.

## Companion Project
Built as a follow-up to [NYC School Attendance Pipeline](https://github.com/aleqiAA/school-data-pipeline), connecting absence rates to academic outcomes.

## Data Sources
- **NYC Regents Exam Results** 2014-2019 (NYC Open Data)
- **NYC Graduation Outcomes** 2012-2019 cohorts (NYC Open Data)

## Project Phases
- ✅ Phase 1: Data ingestion and cleaning (ETL)
- ✅ Phase 2: SQL analytics — scores by exam, school, borough
- ✅ Phase 3: Join with attendance data — absence rate r=-0.834 with graduation rate
- ✅ Phase 4: Machine learning — Random Forest R²=0.697, absence rate drives 87% of feature importance
- 🔄 Phase 5: Streamlit dashboard

## Key Findings
- Absence rate is the strongest predictor of graduation rate (r=-0.834)
- Absence rate alone explains ~70% of graduation rate variance (Random Forest R²=0.697)
- Exam scores contribute minimally once absence is accounted for
- Queens leads both regents pass rates and graduation rates across boroughs

## Folder Structure
```
data/raw/        ← original files, never edited
data/cleaned/    ← cleaned versions
scripts/         ← Python scripts
docs/            ← schema, learning log
reports/         ← output reports
```

## Setup
```
pip install -r requirements.txt
```
