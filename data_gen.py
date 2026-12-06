"""Generate the synthetic LMS dataset. Usage: python data_gen.py [scale]  (1.0 = full size)"""
import sys, numpy as np, pandas as pd, json
from common import *
rng = np.random.default_rng(42); S = float(sys.argv[1]) if len(sys.argv) > 1 else 1.0
CATS = ["Data", "Programming", "Design", "Business", "Language", "Soft Skills"]; LV = ["Beginner", "Intermediate", "Advanced"]
FACTS = {
 "Data": ["A DataFrame stores tabular data in rows and columns.", "Cleaning data means fixing missing values and duplicates.", "A chart helps compare groups at a glance.", "A train test split checks whether a model generalises.", "Averages hide outliers so always inspect the distribution."],
 "Programming": ["A function groups reusable steps under one name.", "Version control records every change to your code.", "Unit tests catch bugs before users do.", "A loop repeats work until a condition is met.", "Readable names make code easier to maintain."],
 "Design": ["Contrast makes text easy to read.", "Whitespace guides the eye through a layout.", "A grid keeps elements aligned and consistent.", "User research shows what people really need.", "Typography sets the tone of a design."],
 "Business": ["A budget plans income against expenses.", "Customer segments group people with similar needs.", "A KPI measures progress toward a goal.", "Cash flow shows money moving in and out.", "Market research reduces the risk of a launch."],
 "Language": ["Vocabulary grows fastest through daily reading.", "Verb tenses show when an action happens.", "Listening practice trains the ear for natural speed.", "Pronunciation improves with shadowing native speakers.", "Grammar rules make sentences clear."],
 "Soft Skills": ["Active listening means repeating what you heard.", "Feedback works best when it is specific and kind.", "Time blocking protects focus for deep work.", "Clear goals keep a team aligned.", "Empathy helps resolve conflict early."]}
SK = {c: [f"{c.lower().replace(' ', '_')}_{i}" for i in range(4)] for c in CATS}
nC, nL, nE = int(200 * S), int(10000 * S), int(50000 * S); nM, nLs, nA = nC * 10, nC * 40, nC * 100
nAt, nCert, nFb, nDp, nIn = int(200000 * S), int(5000 * S), int(30000 * S), int(50000 * S), max(int(200 * S), 5)
cid = np.arange(1, nC + 1); cat = rng.choice(CATS, nC); lv = rng.choice([0, 1, 2], nC, p=[.45, .35, .2]); pre = []
for i in range(nC):
    pool = cid[(lv == lv[i] - 1) & (cat == cat[i])] if lv[i] > 0 else []
    pre.append([int(rng.choice(pool))] if len(pool) else [])   # Intermediate->Beginner, Advanced->Intermediate => DAG
courses = pd.DataFrame({"course_id": cid, "title": [f"{cat[i]} {LV[lv[i]]} Course {i+1}" for i in range(nC)],
 "description": [f"{LV[lv[i]]} course on {cat[i]}. " + " ".join(rng.choice(FACTS[cat[i]], 2, replace=False)) for i in range(nC)],
 "category": cat, "level": [LV[x] for x in lv], "duration_hours": rng.integers(8, 41, nC), "language": rng.choice(["English", "Hindi", "Spanish"], nC),
 "instructor_id": rng.integers(1, nIn + 1, nC), "prerequisites": [json.dumps(p) for p in pre],
 "learning_outcomes": [json.dumps([f"Apply {cat[i]} concepts", f"Complete a {LV[lv[i]]} project"]) for i in range(nC)],
 "is_published": rng.random(nC) < .95, "skills": [json.dumps(list(rng.choice(SK[cat[i]], 2, replace=False))) for i in range(nC)]})
m = np.arange(1, nM + 1); modules = pd.DataFrame({"module_id": m, "course_id": (m - 1) // 10 + 1, "title": [f"Module {(x-1)%10+1}" for x in m], "order": (m - 1) % 10 + 1,
 "duration_hours": rng.integers(1, 5, nM), "learning_objectives": "Understand and apply the module concepts"})
l = np.arange(1, nLs + 1); lc = cat[(l - 1) // 40]; ltitle = [f"{c} lesson {(x-1)%40+1}" for c, x in zip(lc, l)]
lessons = pd.DataFrame({"lesson_id": l, "module_id": (l - 1) // 4 + 1, "course_id": (l - 1) // 40 + 1, "title": ltitle,
 "type": rng.choice(["Video", "Reading", "Interactive", "Quiz"], nLs, p=[.4, .35, .15, .1]), "duration_min": rng.integers(5, 31, nLs), "order": (l - 1) % 4 + 1,
 "content_text": [t + ". " + " ".join(rng.choice(FACTS[c], 3, replace=False)) for t, c in zip(ltitle, lc)]})
for c in cid:  # course material text files for RAG
    sub = lessons[lessons.course_id == c]
    (ROOT / "course_content" / f"course_{c}.txt").write_text("\n".join(f"## {r.lesson_id}|{r.module_id}|{r.title}\n{r.content_text}" for r in sub.itertuples()), encoding="utf-8")
pref = rng.integers(0, 6, (nL, 2))
learners = pd.DataFrame({"learner_id": np.arange(1, nL + 1), "name": [f"Learner {i}" for i in range(1, nL + 1)], "email": [f"learner{i}@example.com" for i in range(1, nL + 1)],
 "country": rng.choice(["India", "USA", "UK", "Brazil", "Germany"], nL), "education_level": rng.choice(["HighSchool", "Bachelor", "Master", "PhD"], nL, p=[.2, .5, .25, .05]),
 "role": rng.choice(["Data Analyst", "Software Engineer", "Designer", "Manager"], nL), "industry": rng.choice(["Tech", "Finance", "Education", "Health"], nL),
 "signup_date": pd.Timestamp("2024-06-01") + pd.to_timedelta(rng.integers(0, 500, nL), "D"), "is_active": rng.random(nL) < .9})
lr = rng.integers(1, nL + 1, nE); ci = np.where(rng.random(nE) < .85, pref[lr - 1, rng.integers(0, 2, nE)], rng.integers(0, 6, nE)); co = np.zeros(nE, int)
for k, c in enumerate(CATS):
    ix = ci == k; co[ix] = rng.choice(cid[cat == c], ix.sum())
e = rng.beta(2, 2, nE); drop = rng.random(nE) < 1 / (1 + np.exp(8 * (e - .35)))
status = np.where(drop, "Dropped", np.where(e > .85, "Completed", np.where(rng.random(nE) < .1, "Paused", "Active")))
enr_at = pd.Timestamp("2025-01-01") + pd.to_timedelta(rng.integers(0, 670, nE), "D")
enr = pd.DataFrame({"enrollment_id": np.arange(1, nE + 1), "learner_id": lr, "course_id": co, "enrolled_at": enr_at,
 "source": rng.choice(["Self", "Assigned", "Cohort"], nE, p=[.6, .25, .15]), "status": status, "final_score": np.clip(100 * e * .92 + 6 + rng.normal(0, 7, nE), 0, 100).round(1)})
nd = np.where(status == "Completed", 40, np.where(drop, rng.poisson(e * 9), rng.poisson(e * 18))).clip(0, 40); nd = np.where(status == "Completed", 40, nd.clip(0, 36))
rep = np.repeat(np.arange(nE), nd); k = np.concatenate([np.arange(n) for n in nd]) if nd.sum() else np.array([], int); gap = rng.integers(1, 6, nE)[rep]
done_at = (enr_at.values[rep] + pd.to_timedelta((k + 1) * gap, "D")); done_at = pd.Series(done_at).clip(upper=NOW)
dur = lessons.set_index("lesson_id").duration_min
lid = (co[rep] - 1) * 40 + 1 + k; tspent = (dur.loc[lid].values * rng.uniform(.4, 1.3, len(rep)) * (.6 + e[rep])).round(1)
progress = pd.DataFrame({"progress_id": np.arange(1, len(rep) + 1), "enrollment_id": rep + 1, "lesson_id": lid, "status": "Completed", "completed_at": done_at.values, "time_spent_min": tspent})
w = (e * (~drop) + .05); ai = rng.choice(nE, nAt, p=w / w.sum()); aid = ((co[ai] - 1) * 10 + rng.integers(0, 10, nAt)) * 10 + rng.integers(0, 10, nAt) + 1
sc = np.clip(e[ai] * 95 + rng.normal(5, 12, nAt), 0, 100).round(1); st = enr_at.values[ai] + pd.to_timedelta(rng.integers(1, 120, nAt), "D")
attempts = pd.DataFrame({"attempt_id": np.arange(1, nAt + 1), "enrollment_id": ai + 1, "assessment_id": aid, "learner_id": lr[ai], "started_at": st, "completed_at": st + pd.to_timedelta(rng.integers(5, 60, nAt), "m"), "score": sc, "passed": sc >= 60})
a = np.arange(1, nA + 1); assess = pd.DataFrame({"assessment_id": a, "module_id": (a - 1) // 10 + 1, "title": [f"Assessment {x}" for x in a], "type": rng.choice(["Quiz", "Assignment", "Project"], nA, p=[.7, .2, .1]), "max_score": 100, "passing_score": 60})
q = np.arange(1, nA * 5 + 1); opts = ["A", "B", "C", "D"]
questions = pd.DataFrame({"question_id": q, "assessment_id": (q - 1) // 5 + 1, "question_text": [f"Question {x}: choose the correct statement" for x in q], "question_type": "MCQ", "options": json.dumps(opts), "correct_answer": rng.choice(opts, len(q)), "points": 2})
comp = enr[enr.status == "Completed"].head(nCert); iss = comp.enrolled_at + pd.to_timedelta(rng.integers(30, 120, len(comp)), "D")
certs = pd.DataFrame({"cert_id": np.arange(1, len(comp) + 1), "learner_id": comp.learner_id.values, "course_id": comp.course_id.values, "issued_at": iss.values, "verification_code": [f"CERT-{x:08d}" for x in range(1, len(comp) + 1)], "expires_at": (iss + pd.Timedelta(days=730)).values})
instr = pd.DataFrame({"instructor_id": np.arange(1, nIn + 1), "name": [f"Instructor {i}" for i in range(1, nIn + 1)], "expertise": rng.choice(CATS, nIn), "rating": rng.uniform(3.5, 5, nIn).round(2), "courses_count": courses.groupby("instructor_id").size().reindex(range(1, nIn + 1)).fillna(0).astype(int).values})
fi = rng.integers(0, nE, nFb); fb = pd.DataFrame({"feedback_id": np.arange(1, nFb + 1), "course_id": co[fi], "learner_id": lr[fi], "rating": np.clip((e[fi] * 4 + 1 + rng.normal(0, .6, nFb)).round(), 1, 5).astype(int),
 "comment": rng.choice(["Clear explanations", "Too fast paced", "Great examples", "Needs more practice", "Videos too long", "Loved the quizzes"], nFb)})
di = rng.integers(0, nE, nDp); ds = pd.DataFrame({"post_id": np.arange(1, nDp + 1), "course_id": co[di], "lesson_id": (co[di] - 1) * 40 + rng.integers(1, 41, nDp), "learner_id": lr[di], "upvotes": rng.integers(0, 20, nDp),
 "text": rng.choice(["How do I get started with this topic?", "I am confused about the quiz.", "Can someone share extra practice?", "The video was helpful, thanks.", "What does the second example mean?", "Is the assignment deadline flexible?"], nDp), "created_at": enr_at.values[di] + pd.to_timedelta(rng.integers(1, 90, nDp), "D")})
for n, d in dict(courses=courses, modules=modules, lessons=lessons, learners=learners, enrollments=enr, progress=progress, assessments=assess, questions=questions, attempts=attempts, certificates=certs, instructors=instr, feedback=fb, discussion_posts=ds).items():
    d.to_csv(D / f"{n}.csv", index=False); print(f"{n}.csv: {len(d)} rows")
