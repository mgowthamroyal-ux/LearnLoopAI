"""Dropout classifier, score regressor (XGBoost + SHAP), skills gap, hybrid recommender. Run: python ml.py"""
import json, numpy as np, pandas as pd, joblib, xgboost as xgb, shap
from scipy.sparse import csr_matrix
from sklearn.metrics import roc_auc_score, average_precision_score, mean_absolute_error
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.decomposition import TruncatedSVD
from common import *
LV = {"Beginner": 0, "Intermediate": 1, "Advanced": 2}
DROP_F = ["progress_pct_at_check", "days_since_enroll", "days_since_last_activity", "avg_time_per_lesson", "quiz_avg_score", "quiz_fail_count", "prior_courses_completed", "prior_dropouts", "course_difficulty", "course_duration_hours", "enrollment_source", "learner_education_level", "learner_role", "country"]
SCORE_F = ["quiz_avg", "quiz_max", "quiz_min", "quiz_trend", "time_per_lesson", "lessons_completed_pct", "prior_course_scores", "prior_avg_score", "learner_education", "course_difficulty"]
ROLE_REQ = {"Data Analyst": ["data_0", "data_1", "data_2", "business_0", "soft_skills_0", "programming_0"], "Software Engineer": ["programming_0", "programming_1", "programming_2", "data_0", "soft_skills_1", "design_0"],
            "Designer": ["design_0", "design_1", "design_2", "soft_skills_0", "business_1", "programming_0"], "Manager": ["business_0", "business_1", "business_2", "soft_skills_0", "soft_skills_1", "data_0"]}
def features():
    c, e, p, a, l, ln = [load(x) for x in ("courses", "enrollments", "progress", "attempts", "lessons", "learners")]
    e = e.merge(c[["course_id", "level", "duration_hours"]], on="course_id").merge(ln[["learner_id", "education_level", "role", "country"]], on="learner_id")
    e["enrolled_at"] = pd.to_datetime(e.enrolled_at); e = e.sort_values(["enrolled_at", "enrollment_id"]).reset_index(drop=True)
    g = p.groupby("enrollment_id").agg(n=("lesson_id", "size"), last=("completed_at", "max"), t=("time_spent_min", "mean")); tot = l.groupby("course_id").size().rename("tot")
    e = e.merge(g, left_on="enrollment_id", right_index=True, how="left").merge(tot, left_on="course_id", right_index=True)
    at = a.sort_values("started_at").groupby("enrollment_id").score.agg(quiz_avg="mean", quiz_max="max", quiz_min="min", quiz_trend=lambda s: s.iloc[-1] - s.iloc[0])
    at["quiz_fail_count"] = a[~a.passed].groupby("enrollment_id").size().reindex(at.index).fillna(0); e = e.merge(at, left_on="enrollment_id", right_index=True, how="left")
    e["n"] = e.n.fillna(0); e["progress_pct_at_check"] = e.n / e.tot; e["lessons_completed_pct"] = e.progress_pct_at_check
    e["days_since_enroll"] = (NOW - e.enrolled_at).dt.days; e["days_since_last_activity"] = (NOW - pd.to_datetime(e["last"]).fillna(e.enrolled_at)).dt.days
    e["avg_time_per_lesson"] = e.t.fillna(0); e["time_per_lesson"] = e.avg_time_per_lesson; e["quiz_fail_count"] = e.quiz_fail_count.fillna(0)
    for k in ("quiz_avg", "quiz_max", "quiz_min", "quiz_trend"): e[k] = e[k].fillna(0)
    e["quiz_avg_score"] = e.quiz_avg; e["course_difficulty"] = e.level.map(LV); e["course_duration_hours"] = e.duration_hours
    for src, dst in (("source", "enrollment_source"), ("education_level", "learner_education_level"), ("role", "learner_role"), ("country", "country")): e[dst] = e[src].astype("category").cat.codes
    e["learner_education"] = e.learner_education_level
    comp = (e.status == "Completed").astype(int); drp = (e.status == "Dropped").astype(int); gb = e.groupby("learner_id")
    e["prior_courses_completed"] = comp.groupby(e.learner_id).cumsum() - comp; e["prior_dropouts"] = drp.groupby(e.learner_id).cumsum() - drp; cnt = gb.cumcount().replace(0, np.nan)
    e["prior_avg_score"] = ((e.quiz_avg.groupby(e.learner_id).cumsum() - e.quiz_avg) / cnt).fillna(0); e["prior_course_scores"] = ((e.final_score.fillna(0).groupby(e.learner_id).cumsum() - e.final_score.fillna(0)) / cnt).fillna(0)
    e["dropout"] = drp; return e
def _split(n): return int(n * .70), int(n * .85)
def train_all():
    e = features(); a, b = _split(len(e)); tr, va, te = e.iloc[:a], e.iloc[a:b], e.iloc[b:]; out = {}
    spw = (tr.dropout == 0).sum() / max((tr.dropout == 1).sum(), 1)
    clf = xgb.XGBClassifier(n_estimators=400, max_depth=5, learning_rate=.05, subsample=.8, colsample_bytree=.8, scale_pos_weight=spw, eval_metric="aucpr", early_stopping_rounds=25, n_jobs=-1)
    clf.fit(tr[DROP_F], tr.dropout, eval_set=[(va[DROP_F], va.dropout)], verbose=False); pr = clf.predict_proba(te[DROP_F])[:, 1]
    out["dropout_roc_auc"] = roc_auc_score(te.dropout, pr); out["dropout_pr_auc"] = average_precision_score(te.dropout, pr); joblib.dump(clf, M / "dropout_xgb.joblib")
    ex = te.sample(min(2000, len(te)), random_state=1); sv = shap.TreeExplainer(clf).shap_values(ex[DROP_F])
    pd.DataFrame({"feature": DROP_F, "mean_abs_shap": np.abs(sv).mean(0)}).sort_values("mean_abs_shap", ascending=False).to_csv(O / "shap_global_dropout.csv", index=False)
    allr = clf.predict_proba(e[DROP_F])[:, 1]; risk = e[["enrollment_id", "learner_id", "course_id", "status"]].assign(dropout_risk=allr.round(4)); risk["flag_intervention"] = risk.dropout_risk >= .6
    drv = {int(i): ", ".join(f"{DROP_F[j]}({s[j]:+.2f})" for j in np.argsort(-np.abs(s))[:5]) for i, s in zip(ex.enrollment_id, sv)}; risk["top5_drivers"] = risk.enrollment_id.map(drv)
    risk.to_csv(O / "dropout_risk.csv", index=False); out["flagged_pct"] = float(risk.flag_intervention.mean())
    d = e[e.final_score.notna()]; a2, b2 = _split(len(d)); tr, va, te = d.iloc[:a2], d.iloc[a2:b2], d.iloc[b2:]
    reg = xgb.XGBRegressor(n_estimators=400, max_depth=4, learning_rate=.05, subsample=.8, early_stopping_rounds=25); reg.fit(tr[SCORE_F], tr.final_score, eval_set=[(va[SCORE_F], va.final_score)], verbose=False)
    out["score_mae"] = mean_absolute_error(te.final_score, reg.predict(te[SCORE_F])); joblib.dump(reg, M / "score_xgb.joblib")
    ex = te.sample(min(2000, len(te)), random_state=1); pd.DataFrame({"feature": SCORE_F, "mean_abs_shap": np.abs(shap.TreeExplainer(reg).shap_values(ex[SCORE_F])).mean(0)}).sort_values("mean_abs_shap", ascending=False).to_csv(O / "shap_global_score.csv", index=False)
    e.to_pickle(M / "features.pkl"); return out
def skills_gap(learner_id, topn=5):
    c, e, ln = load("courses"), load("enrollments"), load("learners"); role = ln.loc[ln.learner_id == learner_id, "role"].iloc[0]
    done = e[(e.learner_id == learner_id) & (e.status == "Completed")].course_id; have = {s for x in c[c.course_id.isin(done)].skills for s in json.loads(x)}
    gap = [s for s in ROLE_REQ[role] if s not in have]; c["cover"] = c.skills.map(lambda x: len(set(json.loads(x)) & set(gap)))
    rec = c[(~c.course_id.isin(done)) & (c.cover > 0)].sort_values(["cover", "course_id"], ascending=[False, True]).head(topn)
    return role, gap, rec[["course_id", "title", "level", "cover"]]
class Recommender:
    def __init__(s, enr=None):
        s.c = load("courses"); s.e = enr if enr is not None else load("enrollments"); s.lids = {l: i for i, l in enumerate(sorted(load("learners").learner_id))}; s.cids = {c: i for i, c in enumerate(s.c.course_id)}
        s.tf = TfidfVectorizer(stop_words="english").fit_transform(s.c.title + " " + s.c.description + " " + s.c.category + " " + s.c.skills)   # swap for sentence-transformers embeddings if desired
        r = s.e.drop_duplicates(["learner_id", "course_id"]); s.M = csr_matrix((np.ones(len(r)), (r.learner_id.map(s.lids), r.course_id.map(s.cids))), shape=(len(s.lids), len(s.cids)))
        svd = TruncatedSVD(20, random_state=0); s.U = svd.fit_transform(s.M); s.V = svd.components_
    @staticmethod
    def _n(x): x = np.asarray(x, float); r = x.max() - x.min(); return (x - x.min()) / r if r > 0 else x * 0
    def recommend(s, learner_id, k=5, hours=None, check_prereq=True):
        li = s.lids[learner_id]; taken = s.M[li].toarray()[0] > 0; prof = np.asarray(s.M[li].dot(s.tf).todense()).ravel() if taken.any() else np.asarray(s.tf.mean(axis=0)).ravel()
        content = s.tf.dot(prof); collab = s.U[li] @ s.V; score = .6 * s._n(content) + .4 * s._n(collab)
        done = set(s.e[(s.e.learner_id == learner_id) & (s.e.status == "Completed")].course_id); ok = ~s.c.course_id.isin(done).values
        if check_prereq: ok &= s.c.prerequisites.map(lambda x: set(json.loads(x)) <= done).values
        if hours: ok &= (s.c.duration_hours <= hours).values
        score = np.where(ok, score, -1); top = np.argsort(-score)[:k]; r = s.c.iloc[top][["course_id", "title", "category", "level", "duration_hours"]].copy(); r["score"] = score[top].round(3); return r
def eval_precision_at_5(n=100):
    e = load("enrollments"); e["enrolled_at"] = pd.to_datetime(e.enrolled_at); c = load("courses").set_index("course_id").category
    cnt = e.groupby("learner_id").size(); test = cnt[cnt >= 6].sample(n, random_state=3).index; hold = e[e.learner_id.isin(test)].sort_values("enrolled_at").groupby("learner_id").tail(2)
    rec = Recommender(e.drop(hold.index)); hits = []
    for l in test:
        cats = set(c.loc[hold[hold.learner_id == l].course_id]); r = rec.recommend(l, 5, check_prereq=False); hits.append(np.mean([x in cats for x in r.category]))
    return float(np.mean(hits))   # relevance = recommended category matches a held-out enrollment's category
if __name__ == "__main__":
    m = train_all(); m["course_precision_at_5"] = eval_precision_at_5(); json.dump(m, open(O / "metrics.json", "w"), indent=2); print(json.dumps(m, indent=2))
