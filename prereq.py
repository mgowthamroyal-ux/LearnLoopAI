"""Course -> Module -> Lesson -> Assessment hierarchy, prerequisite DAG, enrollment + progress engine."""
import json, networkx as nx, pandas as pd
from common import *
class Engine:
    def __init__(s):
        s.c = load("courses").set_index("course_id"); s.l = load("lessons"); s.a = load("assessments"); s.enr = load("enrollments"); s.prog = load("progress")
        s.g = nx.DiGraph(); s.g.add_nodes_from(s.c.index)
        for cid, r in s.c.iterrows():
            for p in json.loads(r.prerequisites): s.g.add_edge(p, cid)
        if not nx.is_directed_acyclic_graph(s.g): raise ValueError(f"Prerequisite cycle: {nx.find_cycle(s.g)}")
        s.accessed = set(); s.access_t = {}
    def get_prerequisites(s, course_id):
        r = sorted(nx.ancestors(s.g, course_id)); audit("prereq_check", course=course_id, prereqs=r); return r
    def _done_courses(s, learner_id):
        return set(s.enr[(s.enr.learner_id == learner_id) & (s.enr.status == "Completed")].course_id)
    def can_enroll(s, learner_id, course_id):
        if course_id not in s.c.index: return {"allowed": False, "missing": ["COURSE_NOT_FOUND"]}
        if not s.c.loc[course_id, "is_published"]: return {"allowed": False, "missing": ["COURSE_NOT_PUBLISHED"]}
        done = s._done_courses(learner_id); miss = [p for p in s.get_prerequisites(course_id) if p not in done]
        if s.c.loc[course_id, "level"] == "Advanced" and not any(s.c.loc[x, "level"] == "Intermediate" for x in done): miss.append("ANY_INTERMEDIATE_COURSE")
        r = {"allowed": not miss, "missing": miss}; audit("can_enroll", learner=learner_id, course=course_id, **r); return r
    def enroll(s, learner_id, course_id, source="Self", by=None):
        if source == "Self" or source == "Cohort":
            r = s.can_enroll(learner_id, course_id)
            if not r["allowed"]: return r
        dup = s.enr[(s.enr.learner_id == learner_id) & (s.enr.course_id == course_id) & s.enr.status.isin(["Active", "Paused"])]
        if len(dup): return {"allowed": False, "missing": ["ALREADY_ENROLLED"], "enrollment_id": int(dup.iloc[0].enrollment_id)}
        eid = int(s.enr.enrollment_id.max()) + 1
        s.enr.loc[len(s.enr)] = {"enrollment_id": eid, "learner_id": learner_id, "course_id": course_id, "enrolled_at": pd.Timestamp.now().isoformat(), "source": source, "status": "Active", "final_score": None}
        audit("enrollment", enrollment=eid, learner=learner_id, course=course_id, source=source, by=by); return {"allowed": True, "missing": [], "enrollment_id": eid}
    def bulk_enroll(s, learner_ids, course_id, source="Assigned", by=None):
        return {int(l): s.enroll(int(l), course_id, source, by) for l in learner_ids}
    def _course_of(s, eid): return int(s.enr.loc[s.enr.enrollment_id == eid, "course_id"].iloc[0])
    def _done_lessons(s, eid): return set(s.prog[(s.prog.enrollment_id == eid) & (s.prog.status == "Completed")].lesson_id)
    def course_lessons(s, cid): return s.l[s.l.course_id == cid].sort_values("lesson_id")
    def get_next_lesson(s, eid):
        ls = s.course_lessons(s._course_of(eid)); done = s._done_lessons(eid); rest = ls[~ls.lesson_id.isin(done)]
        return None if rest.empty else rest.iloc[0].to_dict()
    def can_access_lesson(s, eid, lesson_id):
        ls = s.course_lessons(s._course_of(eid)); done = s._done_lessons(eid); earlier = ls[ls.lesson_id < lesson_id].lesson_id
        miss = [int(x) for x in earlier if x not in done]; ok = not miss; audit("lesson_access_check", enrollment=eid, lesson=lesson_id, allowed=ok); return {"allowed": ok, "missing": miss[:5]}
    def access_lesson(s, eid, lesson_id, minutes=0.0):
        r = s.can_access_lesson(eid, lesson_id)
        if r["allowed"]: s.accessed.add((eid, lesson_id)); s.access_t[(eid, lesson_id)] = s.access_t.get((eid, lesson_id), 0) + minutes
        return r
    def complete_lesson(s, eid, lesson_id, time_spent_min):
        if (eid, lesson_id) not in s.accessed: return {"ok": False, "reason": "Lesson was not accessed first"}
        dur = float(s.l.loc[s.l.lesson_id == lesson_id, "duration_min"].iloc[0])
        if time_spent_min < dur * 0.3: return {"ok": False, "reason": f"Time spent {time_spent_min} min is below 30% of lesson duration ({dur*.3:.1f} min)"}
        s.prog.loc[len(s.prog)] = {"progress_id": int(s.prog.progress_id.max()) + 1, "enrollment_id": eid, "lesson_id": lesson_id, "status": "Completed", "completed_at": pd.Timestamp.now().isoformat(), "time_spent_min": time_spent_min}
        audit("lesson_completion", enrollment=eid, lesson=lesson_id, minutes=time_spent_min)
        nl = s.get_next_lesson(eid)
        if nl is None: s.enr.loc[s.enr.enrollment_id == eid, "status"] = "Completed"
        return {"ok": True, "metrics": s.progress_metrics(eid)}
    def can_attempt_assessment(s, eid, assessment_id):
        mod = int(s.a.loc[s.a.assessment_id == assessment_id, "module_id"].iloc[0]); need = set(s.l[s.l.module_id == mod].lesson_id); miss = sorted(need - s._done_lessons(eid))
        return {"allowed": not miss, "missing": miss}
    def progress_metrics(s, eid):
        ls = s.course_lessons(s._course_of(eid)); p = s.prog[(s.prog.enrollment_id == eid) & (s.prog.status == "Completed")]
        n = len(p); last = pd.to_datetime(p.completed_at, format="mixed").max() if n else pd.NaT; start = pd.to_datetime(s.enr.loc[s.enr.enrollment_id == eid, "enrolled_at"].iloc[0], format="mixed")
        pace = n / max((last - start).days, 1) if n else 0
        pred = (pd.Timestamp.now().normalize() + pd.Timedelta(days=int((len(ls) - n) / pace))) if pace else None
        at = load("attempts"); at = at[at.enrollment_id == eid]
        return {"lessons_completed": n, "total_lessons": len(ls), "progress_pct": round(100 * n / len(ls), 1), "total_time_spent_min": round(p.time_spent_min.sum(), 1),
                "avg_time_per_lesson": round(p.time_spent_min.mean(), 1) if n else 0, "quiz_avg_score": round(at.score.mean(), 1) if len(at) else None,
                "last_activity_date": last, "days_since_last_activity": max(0, (pd.Timestamp.now() - last).days) if n else None, "predicted_completion_date": pred}
    def snapshots(s, limit=2000):
        rows = [{"enrollment_id": e, **s.progress_metrics(e)} for e in s.enr.enrollment_id.head(limit)]
        pd.DataFrame(rows).to_csv(O / "progress_snapshots.csv", index=False); return len(rows)
