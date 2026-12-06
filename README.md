# AI-Powered LMS (AgentAI-058)

## Setup
```
python -m venv venv && venv\Scripts\activate      # Windows (source venv/bin/activate on Linux/Mac)
pip install -r requirements.txt
copy .env.example .env                             # add OPENAI_API_KEY
python data_gen.py          # creates data/*.csv and course_content/*.txt
python ml.py                # trains XGBoost models, SHAP, recommender evaluation -> models/, output/metrics.json
python rag.py ingest        # fills chroma_db/ (MAX_LESSONS env var, default 1000; set 8000 for all)
python rag.py eval          # RAG grounded accuracy + citation correctness on 40 questions (needs OPENAI_API_KEY)
streamlit run app.py
```
Without OPENAI_API_KEY every GenAI feature returns an offline fallback and logs the failure (logs/genai_log.csv).

## Data schema
13 CSVs in data/ (courses, modules, lessons, learners, enrollments, progress, assessments, questions, attempts, certificates, instructors, feedback, discussion_posts). Extra column: attempts.enrollment_id. Patterns injected: early dropouts, fast finishers, low scorers. Category affinity per learner drives the recommender.

## Course schema and prerequisite rules
Course -> Module (10/course) -> Lesson (4/module) -> Assessment (10/module). Prerequisites are a networkx DAG (cycles rejected).
(a) Enrollment needs all ancestor prerequisites completed; (b) Advanced needs any completed Intermediate; (c) a lesson needs all earlier lessons completed; (d) an assessment needs all module lessons completed; (e) a lesson can only be completed after access and with time_spent >= 30% of duration. Every check is written to logs/audit_log.csv.
Note: historical synthetic enrollments do not follow these rules; the engine applies them to new enrollments.

## Assessment policy
Pass mark 60/100. Certificate: 100% lessons completed and best score >= 60 on every attempted assessment. Certificates expire after 730 days.

## RBAC matrix
| Tab | Learner | Instructor | Admin | Auditor |
|---|---|---|---|---|
| Dashboard, Courses | own scope | own courses | all | read-only |
| Modules, Lessons, Assessments, Discussion | yes | own courses | yes | no |
| Enrollments, Progress | own | own courses | all | read-only |
| Recommender, Learning Assistant, Simulator | yes | no | yes | no |
| Certificates | own | no | all | read-only |
| Analytics | no | yes | yes | read-only |
| Reports | own | yes | yes | yes |
| Admin | no | no | yes | read-only |

## Outputs
output/: metrics.json, dropout_risk.csv, shap_global_*.csv, generated_quizzes/, module_summaries/, study_plans/, progress_reports/, discussion_summaries/, certificates/, learning_assistant_log.csv. logs/: audit_log.csv, genai_log.csv.
