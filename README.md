# Final Project: Solving an Edutech Institution's Business Problem

## Business Understanding

**Jaya Jaya Institut** is a higher education institution established in 2000 that has produced many reputable graduates. Despite its strong academic reputation, the institution faces a critical challenge: a high student **dropout** rate. Based on historical data covering **4,424 students**, **1,421 students (32.12%)** dropped out, **2,209 students (49.93%)** graduated (*Graduate*), and **794 students (17.95%)** are currently active (*Enrolled*).

Having nearly one in three students fail to complete their studies directly impacts institutional reputation, academic effectiveness, and operational sustainability. Therefore, Jaya Jaya Institut needs a data-driven monitoring dashboard and an early warning system capable of identifying at-risk students as early as possible so targeted guidance and intervention programs can be delivered promptly.

### Business Problems
1. **High student dropout rate (32.12%)** across study programs without a proactive early-risk detection mechanism.
2. **Lack of quantitative visibility into the primary drivers of dropout**—spanning early academic performance (Semesters 1 & 2), financial factors (tuition payment status, debt, scholarships), demographic attributes, and attendance schedules.
3. **Absence of a centralized business dashboard** for institutional leadership and academic teams to monitor student performance and dropout risk across departments.
4. **No ready-to-use machine learning prototype** for academic advisors to score individual students or screen active (*Enrolled*) cohorts for immediate intervention.

### Project Scope
This project covers the complete end-to-end data science lifecycle:
1. **Business & Data Understanding**: Comprehensive exploratory data analysis (EDA) of 4,424 student records (37 attributes) across academic, financial, demographic, and study-program dimensions in [`notebook.ipynb`](notebook.ipynb).
2. **Data Preparation & Feature Engineering**: Splitting resolved outcomes (`Dropout` vs. `Graduate`, n = 3,630) for supervised learning while reserving active students (`Enrolled`, n = 794) as a live early-warning inference cohort; engineering 7 domain features (`Sem1_approval_rate`, `Sem2_approval_rate`, `Total_approved_units`, `Avg_sem_grade`, `Grade_diff`, `Approved_diff`, `Financial_risk_score`); and building a leakage-free preprocessing pipeline.
3. **Modeling & Evaluation**: Comparing 4 classification algorithms (*Logistic Regression*, *Random Forest*, *Gradient Boosting*, and *Extra Trees*) via 5-Fold Stratified Cross-Validation followed by hyperparameter tuning (`GridSearchCV`). The final model (**Tuned Gradient Boosting Classifier**) achieves **93.25% Accuracy**, **90.94% Precision**, **91.90% Recall**, **91.42% F1-Score**, and **0.9728 ROC-AUC** on the holdout test set.
4. **Business Dashboard**: Building an interactive **Metabase** dashboard (`metabase.db.mv.db`) featuring 4 executive KPIs, 8 analytical charts covering key dropout drivers, and 4 interactive filters.
5. **Machine Learning Prototype Deployment**: Building and deploying an interactive **Streamlit** web application (`app.py`) to **Streamlit Community Cloud** supporting individual risk assessment, batch CSV/active-cohort screening, and automated intervention recommendations.

### Preparation

**Data source:** [Dicoding Academy — Students' Performance Dataset](https://github.com/dicodingacademy/dicoding_dataset/tree/main/students_performance) (adapted from the UCI Machine Learning Repository: *Predict Students' Dropout and Academic Success*, Realinho et al., 2021). A local copy is included in [`data.csv`](data.csv).

**Environment setup:**
```bash
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate         # Windows

# 2. Install all project dependencies
pip install -r requirements.txt
```

## Business Dashboard

The business dashboard was built using **Metabase** under the title **"Jaya Jaya Institut — Student Dropout & Performance Dashboard"** and exported as a fully self-contained database instance in [`metabase.db.mv.db`](metabase.db.mv.db) (embedding all 4,424 decoded student records, saved questions, and dashboard definitions so it works offline without external database dependencies).

![Jaya Jaya Institut Business Dashboard](dashboard.jpg)

### Metabase Login Credentials
- **Email:** `root@mail.com`
- **Password:** `root123`

### How to Run the Metabase Dashboard from `metabase.db.mv.db`
```bash
docker run -d -p 3000:3000 \
  -v "$(pwd)/metabase.db.mv.db:/metabase.db/metabase.db.mv.db" \
  --name metabase \
  metabase/metabase
```
Once the container is running, open `http://localhost:3000`, sign in with the credentials above, and navigate to **Jaya Jaya Institut Analytics** → **Jaya Jaya Institut — Student Dropout & Performance Dashboard**.

### Dashboard Components & Key Findings
The dashboard includes **4 interactive filters** (*Study Program*, *Gender*, *Attendance Time*, and *Scholarship Holder*) and **12 visualization cards**:
1. **Executive KPI Summary**: Total Students (**4,424**), Total Dropouts (**1,421**), Dropout Rate (**32.1%**), and Graduation Rate (**49.9%**).
2. **Student Status Distribution (Donut Chart)**: Displays the overall breakdown across *Graduate* (49.9%), *Dropout* (32.1%), and *Enrolled* (18.0%).
3. **Dropout Rate by Tuition Fee Status & Financial Profile (Bar & Row Charts)**: Highlights an extreme **86.6%** dropout rate among students whose tuition fees are not up to date (vs. **24.7%** for up-to-date students) and **67.1%** among *Debtors without Scholarships* (vs. **10.1%** among *Non-Debtor Scholarship Holders*).
4. **Academic Performance Gap — Sem 1 vs. Sem 2 (Grouped Bar Charts)**: Dropout students pass an average of only **2.55 units in Semester 1** and decline to **1.94 units in Semester 2** (average grade dropping from **7.26 → 5.90**), far behind graduates (**6.23 → 6.18 units**; average grade **12.64 → 12.70**).
5. **Dropout Rate by Age Group & Gender–Attendance Schedule (Bar Charts)**: Older enrollees aged **26–35 (57.6%)** and **36+ (53.1%)** as well as **Male – Evening (55.6%)** students exhibit the highest demographic risk.
6. **Dropout Rate by Study Program (Bar Chart — All 17 Programs)**: Ranks every study program from highest risk—*Biofuel Production Technologies* (66.7%), *Equinculture* (55.3%), *Informatics Engineering* (54.1%), and *Management (Evening)* (50.7%)—to highest retention—*Nursing* (15.4%) and *Social Service* (18.3%).

## Running the Machine Learning System

The early-warning machine learning prototype is built with **Streamlit** ([`app.py`](app.py)) powered by the trained **Tuned Gradient Boosting Classifier** stored in [`model/dropout_model.joblib`](model/dropout_model.joblib).

**Key prototype features:**
- **Individual Risk Prediction**: User-friendly form for student demographics, financial status, and Semester 1–2 academic metrics (including quick High/Medium/Low risk simulation presets), displaying an interactive **Dropout Risk Gauge**, detected risk factors, and tailored advising recommendations.
- **Batch & Active Cohort Screening**: Supports CSV file uploads as well as one-click risk scoring across all **794 currently active (`Enrolled`) students**, complete with a risk distribution histogram and downloadable CSV report.
- **Model Performance & Insights**: Displays evaluation metrics and the top 10 most influential predictive features.

**Live Streamlit Community Cloud Prototype:**
> 🔗 **[https://student-dropout-early-warning-system-8mevukwrron9askjqq5mwt.streamlit.app/](https://student-dropout-early-warning-system-8mevukwrron9askjqq5mwt.streamlit.app/)**

**Running the prototype locally:**
```bash
# Ensure your virtual environment is active and dependencies are installed
pip install -r requirements.txt

# Launch the Streamlit application
streamlit run app.py
```
The application will be accessible in your browser at `http://localhost:8501`.

## Conclusion

1. **Severe Dropout Challenge Requiring Proactive Intervention**: Out of 4,424 students at Jaya Jaya Institut, **32.12% (1,421 students)** dropped out—nearly one-third of the total student body.
2. **First-Year Academic Progression Is the Strongest Predictor**: Feature importance analysis confirms that **`Sem2_approval_rate` (69.8%)**, **`Sem1_approval_rate` (7.1%)**, **`Tuition_fees_up_to_date` (3.9%)**, and **`Total_approved_units` (2.9%)** dominate dropout prediction. Declining course pass rates and grades between Semester 1 and Semester 2 serve as the clearest early warning signal.
3. **Financial Distress Dramatically Amplifies Dropout Risk**: Students with overdue tuition fees drop out at an alarming **86.6%** rate (3.5× higher than those with up-to-date payments), and debtors without scholarships face a **67.1%** dropout rate. Conversely, scholarships reduce overall dropout to **12.2%** (**10.1%** for non-debtor scholarship recipients).
4. **High-Risk Segments Across Age, Schedule, and Study Programs**: Mature enrollees aged ≥ 26 (>53% dropout), evening-attendance students (42.9%, peaking at 55.6% for *Male – Evening*), and specific programs (*Equinculture* 55.3%, *Informatics Engineering* 54.1%, *Management Evening* 50.7%) require targeted structural support.
5. **Production-Ready Early Warning Model**: The final **Tuned Gradient Boosting Classifier** achieves **0.9728 ROC-AUC**, **91.42% F1-Score**, **91.90% Recall**, **90.94% Precision**, and **93.25% Accuracy** on the holdout test set. Applied to the **794 currently active (`Enrolled`) students**, the model flags **333 students (41.9%) as High Risk (≥65%)** and **131 students (16.5%) as Medium Risk (35%–65%)**, providing an immediately actionable priority list for academic counseling.

### Recommended Action Items

- **Operationalize Early-Warning Screening After Semester 1 and Mid-Semester 2**: Require academic advisors to run cohort screenings using the deployed Streamlit prototype at the end of Semester 1 and mid-Semester 2, prioritizing intensive mentoring for the **333 High-Risk active (`Enrolled`) students** and any student with a course approval rate below 60% or declining semester grades.
- **Launch Proactive Tuition Restructuring & Rapid Financial Relief**: Because 86.6% of students with overdue tuition eventually drop out, the finance office should trigger automated outreach within 14 days of a missed payment to offer flexible installment plans, temporary deferrals, or emergency aid—rather than relying solely on administrative enrollment blocks.
- **Expand Risk-Targeted Retention Scholarships**: Scholarships cut dropout rates from 38.7% to 12.2%. Allocate a dedicated portion of institutional aid to non-scholarship students showing early financial distress (*debtor* or overdue tuition) who maintain viable academic potential.
- **Implement Structured Tutoring and Curriculum Audits in High-Risk Programs**: Conduct first-year bottleneck course audits in high-dropout departments (*Informatics Engineering* 54.1%, *Equinculture* 55.3%, *Management Evening* 50.7%, *Basic Education* 44.3%), introduce mandatory peer tutoring/remedial workshops, and replicate retention best practices from *Nursing* (15.4%) and *Social Service* (18.3%).
- **Provide Flexible Learning Support for Mature (≥26) and Evening Students**: To address >53% dropout among students aged 26+ and 55.6% among *Male – Evening* students, offer asynchronous lecture recordings, evening/weekend advising slots, and work–study time-management coaching.
- **Institutionalize Monthly Dashboard Reviews via Metabase**: Integrate the Metabase dashboard (`metabase.db.mv.db`) into monthly faculty and leadership review meetings to track dropout KPIs, tuition delinquency trends, and the measurable impact of intervention programs across semesters.
