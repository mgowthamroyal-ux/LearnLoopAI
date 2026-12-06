"""Streamlit LMS. Run: streamlit run app.py"""

import json
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st
import joblib

from common import *
import prereq, ml, genai, rag, certs

st.set_page_config(
    "AI-Powered LMS",
    layout="wide",
    initial_sidebar_state="expanded"
)

import theme

theme.apply()


@st.cache_resource
def eng():
    return prereq.Engine()


@st.cache_resource
def rec():
    return ml.Recommender()


@st.cache_data
def T(n):
    return load(n)


@st.cache_resource
def models():
    return (
        joblib.load(M / "dropout_xgb.joblib"),
        pd.read_pickle(M / "features.pkl")
    )


try:
    E = eng()

    C, Ln, En, Ls, Mo, As = (
        T("courses"),
        T("learners"),
        E.enr,
        T("lessons"),
        T("modules"),
        T("assessments"),
    )

    Pr = E.prog

except FileNotFoundError as ex:
    st.error(f"{ex}")
    st.stop()


ALL = [
    "Dashboard",
    "Courses",
    "Modules",
    "Lessons",
    "Enrollments",
    "Progress",
    "Assessments",
    "Recommender",
    "Learning Assistant",
    "Discussion",
    "Certificates",
    "Analytics",
    "Reports",
    "Admin",
    "Simulator",
]


RBAC = {
    "Learner": [
        "Dashboard",
        "Courses",
        "Modules",
        "Lessons",
        "Enrollments",
        "Progress",
        "Assessments",
        "Recommender",
        "Learning Assistant",
        "Discussion",
        "Certificates",
        "Reports",
        "Simulator",
    ],

    "Instructor": [
        "Dashboard",
        "Courses",
        "Modules",
        "Lessons",
        "Enrollments",
        "Progress",
        "Assessments",
        "Discussion",
        "Analytics",
        "Reports",
    ],

    "Admin": ALL,

    "Auditor": [
        "Dashboard",
        "Courses",
        "Enrollments",
        "Progress",
        "Analytics",
        "Certificates",
        "Reports",
        "Admin",
    ],
}


role = st.sidebar.selectbox(
    "Role",
    list(RBAC),
    index=2
)

uid = (
    st.sidebar.number_input(
        "Learner ID" if role == "Learner" else "Instructor ID",
        1,
        10000,
        1
    )
    if role in ("Learner", "Instructor")
    else None
)

rw = role != "Auditor"

st.sidebar.caption(
    "Auditor is read-only."
    if not rw
    else f"Signed in as {role}"
)

if role == "Learner":
    my_c = None
    sc_en = En[En.learner_id == uid]

elif role == "Instructor":
    my_c = C[C.instructor_id == uid].course_id
    sc_en = En[En.course_id.isin(my_c)]

else:
    my_c = None
    sc_en = En

sc_c = C[C.course_id.isin(my_c)] if my_c is not None else C


def course_pick(k, own=False):

    d = sc_c if role == "Instructor" else C

    return st.selectbox(
        "Course",
        d.course_id,
        format_func=lambda x: f"{x}: {C.set_index('course_id').title[x]}",
        key=k,
    )


def narrative_stats(r):

    n = max(len(r), 1)

    months = pd.to_datetime(
        r.enrolled_at,
        format="mixed"
    ).dt.to_period("M")

    by_month = months.value_counts().sort_index()

    if len(by_month) > 2 and by_month.iloc[-1] < 0.5 * by_month.median():
        by_month = by_month.iloc[:-1]

    prev = int(by_month.iloc[-2]) if len(by_month) > 1 else 0

    top = (
        r.merge(C[["course_id", "title"]], on="course_id")
        .groupby("title")
        .size()
        .nlargest(5)
    )

    fb = T("feedback")
    fb = fb[fb.course_id.isin(r.course_id.unique())]

    return {
        "period": f"{months.min()} to {months.max()}",
        "enrollments": int(n),
        "completed": int((r.status == "Completed").sum()),
        "dropped": int((r.status == "Dropped").sum()),

        "completion_rate_pct": round(
            100 * float((r.status == "Completed").mean()), 1
        ),

        "dropout_rate_pct": round(
            100 * float((r.status == "Dropped").mean()), 1
        ),

        "avg_final_score": round(float(r.final_score.mean()), 1),

        "latest_full_month": str(by_month.index[-1]),

        "latest_full_month_enrollments": int(by_month.iloc[-1]),

        "previous_month_enrollments": prev,

        "top_5_courses_by_enrollments": {
            k: int(v) for k, v in top.items()
        },

        "avg_feedback_rating": round(float(fb.rating.mean()), 2),

        "most_common_feedback_comments": (
            fb.comment.value_counts().head(3).to_dict()
        ),

        "certificates_issued": int(len(T("certificates"))),

        "quiz_attempts_total": int(len(T("attempts"))),
    }


tabs = dict(zip(RBAC[role], st.tabs(RBAC[role])))


# =========================================================
# 1. DASHBOARD
# =========================================================

if "Dashboard" in tabs:

    with tabs["Dashboard"]:

        r = sc_en

        ncomp = (r.status == "Completed").sum()
        ndrop = (r.status == "Dropped").sum()
        n = max(len(r), 1)

        a = st.columns(5)

        a[0].metric(
            "Active learners",
            r[r.status == "Active"].learner_id.nunique()
        )

        a[1].metric(
            "Enrollments (MTD)",
            int(
                (
                    pd.to_datetime(
                        r.enrolled_at,
                        format="mixed"
                    ) >= NOW.replace(day=1)
                ).sum()
            )
        )

        a[2].metric("Completion rate", f"{ncomp/n:.1%}")

        a[3].metric("Dropout rate", f"{ndrop/n:.1%}")

        a[4].metric("Avg score", f"{r.final_score.mean():.1f}")

        tr = (
            r.assign(
                m=pd.to_datetime(
                    r.enrolled_at,
                    format="mixed"
                ).dt.to_period("M").astype(str)
            )
            .groupby("m")
            .size()
            .reset_index(name="enrollments")
        )

        st.plotly_chart(
            px.line(
                tr,
                x="m",
                y="enrollments",
                title="Enrollment trend"
            ),
            width="stretch",
            theme=None
        )

        if role in ("Admin", "Auditor", "Instructor"):

            if st.button("Generate GenAI analytics narrative"):

                st.write(
                    genai.analytics_narrative(
                        narrative_stats(r)
                    )
                )


# =========================================================
# 2. COURSES
# =========================================================

if "Courses" in tabs:

    with tabs["Courses"]:

        q = st.text_input("Filter by title/category")

        lv = st.multiselect(
            "Level",
            ["Beginner", "Intermediate", "Advanced"]
        )

        d = sc_c

        if q:
            d = d[
                d.title.str.contains(q, case=False)
                | d.category.str.contains(q, case=False)
            ]

        if lv:
            d = d[d.level.isin(lv)]

        st.dataframe(
            d.drop(columns=["skills"]),
            width="stretch"
        )

        cid = course_pick("cdet")

        st.write(
            "Prerequisites (all ancestors):",
            E.get_prerequisites(cid)
        )

        st.json(
            json.loads(
                C.set_index("course_id").learning_outcomes[cid]
            )
        )

        if role in ("Admin", "Instructor"):

            with st.expander("Create course"):

                t = st.text_input("Title")

                lvl = st.selectbox(
                    "Level ",
                    ["Beginner", "Intermediate", "Advanced"]
                )

                pq = st.text_input(
                    "Prerequisite course IDs (comma separated)"
                )

                if st.button("Create"):

                    try:

                        ids = [
                            int(x)
                            for x in pq.split(",")
                            if x.strip()
                        ]

                        row = {
                            "course_id": int(C.course_id.max()) + 1,
                            "title": t,
                            "description": t,
                            "category": "Data",
                            "level": lvl,
                            "duration_hours": 10,
                            "language": "English",
                            "instructor_id": int(uid or 1),
                            "prerequisites": json.dumps(ids),
                            "learning_outcomes": "[]",
                            "is_published": True,
                            "skills": "[]",
                        }

                        import networkx as nx

                        g = E.g.copy()

                        g.add_edges_from(
                            (p, row["course_id"])
                            for p in ids
                        )

                        if not nx.is_directed_acyclic_graph(g):
                            raise ValueError("Cycle detected")

                        pd.concat(
                            [C, pd.DataFrame([row])]
                        ).to_csv(
                            D / "courses.csv",
                            index=False
                        )

                        audit("course_created", **row)

                        st.cache_data.clear()

                        st.success("Created. Reload the app.")

                    except Exception as ex:

                        st.error(f"Could not create course: {ex}")


# =========================================================
# 3. MODULES
# =========================================================

if "Modules" in tabs:

    with tabs["Modules"]:

        cid = course_pick("mod")

        md = Mo[Mo.course_id == cid]

        st.dataframe(md, width="stretch")

        mid = st.selectbox(
            "Module",
            md.module_id
        )

        ll = Ls[Ls.module_id == mid]

        st.dataframe(
            ll[
                [
                    "lesson_id",
                    "title",
                    "type",
                    "duration_min"
                ]
            ]
        )

        if st.button("Generate module summary (GenAI)"):

            st.write(
                genai.module_summary(
                    mid,
                    f"Module {mid} of course {cid}",
                    ll.title.tolist()
                )
            )


# =========================================================
# 4. LESSONS
# =========================================================

if "Lessons" in tabs:

    with tabs["Lessons"]:

        cid = course_pick("les")

        l2 = Ls[Ls.course_id == cid]

        lid = st.selectbox(
            "Lesson",
            l2.lesson_id,
            format_func=lambda x: l2.set_index("lesson_id").title[x]
        )

        row = l2[l2.lesson_id == lid].iloc[0]

        st.write(
            f"**{row.title}** ({row.type}, {row.duration_min} min)"
        )

        st.info(row.content_text)


# =========================================================
# 5. ENROLLMENTS
# =========================================================

if "Enrollments" in tabs:

    with tabs["Enrollments"]:

        st.dataframe(
            sc_en.tail(500),
            width="stretch"
        )

        if rw and role in ("Learner", "Admin", "Instructor"):

            c1, c2 = st.columns(2)

            lid = (
                st.number_input(
                    "Learner ID ",
                    1,
                    10000,
                    int(uid or 1)
                )
                if role != "Learner"
                else int(uid)
            )

            cid = c1.selectbox(
                "Course to enroll",
                C.course_id,
                key="enr"
            )

            src = c2.selectbox(
                "Mode",
                (
                    [
                        "Self",
                        "Assigned",
                        "Cohort",
                        "Corporate bulk"
                    ]
                    if role != "Learner"
                    else ["Self"]
                )
            )

            if st.button("Enroll"):

                if src == "Corporate bulk":

                    res = E.bulk_enroll(
                        range(lid, lid + 25),
                        cid,
                        "Assigned",
                        role
                    )

                else:

                    res = E.enroll(
                        lid,
                        cid,
                        src,
                        role
                    )

                if src == "Corporate bulk" or res.get("allowed"):

                    st.success(f"Result: {str(res)[:600]}")

                else:

                    st.error(f"Result: {str(res)[:600]}")


# =========================================================
# 6. PROGRESS
# =========================================================

if "Progress" in tabs:

    with tabs["Progress"]:

        pool = sc_en.enrollment_id.head(2000)

        eid = st.selectbox(
            "Enrollment",
            pool
        )

        mt = E.progress_metrics(int(eid))

        st.json({
            k: str(v)
            for k, v in mt.items()
        })

        st.progress(
            min(mt["progress_pct"] / 100, 1.0)
        )

        p = Pr[Pr.enrollment_id == eid].copy()

        p["completed_at"] = pd.to_datetime(
            p.completed_at,
            format="mixed"
        )

        if len(p):

            st.plotly_chart(
                px.scatter(
                    p,
                    x="completed_at",
                    y="time_spent_min",
                    title="Lesson timeline (time spent)"
                ),
                width="stretch",
                theme=None
            )

        at = T("attempts")

        at = at[at.enrollment_id == eid]

        st.write(
            "Quiz attempts",
            at[
                [
                    "assessment_id",
                    "score",
                    "passed",
                    "started_at"
                ]
            ]
        )

        nl = E.get_next_lesson(int(eid))

        if nl and rw and role == "Learner":

            st.write(
                f"Next lesson: **{nl['title']}**"
            )

            mins = st.number_input(
                "Minutes spent",
                0.0,
                120.0,
                float(nl["duration_min"])
            )

            if st.button("Access and mark complete"):

                E.access_lesson(
                    int(eid),
                    nl["lesson_id"],
                    mins
                )

                r = E.complete_lesson(
                    int(eid),
                    nl["lesson_id"],
                    mins
                )

                if r["ok"]:

                    st.success("Completed")

                else:

                    st.warning(r["reason"])


# =========================================================
# 7. ASSESSMENTS
# =========================================================

if "Assessments" in tabs:

    with tabs["Assessments"]:

        eid = st.selectbox(
            "Enrollment ",
            sc_en.enrollment_id.head(500),
            key="asenr"
        )

        cid = int(
            En[En.enrollment_id == eid].course_id.iloc[0]
        )

        aid = st.selectbox(
            "Assessment",
            As[
                As.module_id.isin(
                    Mo[Mo.course_id == cid].module_id
                )
            ].assessment_id.head(30)
        )

        chk = E.can_attempt_assessment(
            int(eid),
            int(aid)
        )

        st.write(
            "Can attempt:",
            chk["allowed"],
            (
                ""
                if chk["allowed"]
                else f"- finish lessons {chk['missing'][:6]} first"
            )
        )

        lsn = Ls[
            Ls.module_id
            == int(
                As[As.assessment_id == aid].module_id.iloc[0]
            )
        ].iloc[0]

        if st.button("Generate quiz from lesson (GenAI)"):

            q = genai.gen_quiz(
                lsn.content_text,
                int(lsn.lesson_id)
            )

            st.session_state["quiz"] = q

        if "quiz" in st.session_state:

            st.json(st.session_state["quiz"])


# =========================================================
# 8. RECOMMENDER
# =========================================================

if "Recommender" in tabs:

    with tabs["Recommender"]:

        lid = (
            int(uid)
            if role == "Learner"
            else st.number_input(
                "Learner",
                1,
                10000,
                1,
                key="rl"
            )
        )

        hrs = st.slider(
            "Time budget: max course hours",
            8,
            40,
            40
        )

        st.subheader("Next-best courses")

        st.dataframe(
            rec().recommend(
                lid,
                5,
                hrs
            )
        )

        role_, gap, rr = ml.skills_gap(lid)

        st.subheader(f"Skills gap for {role_}")

        st.write(
            "Missing skills:",
            gap or "none"
        )

        st.dataframe(rr)

        e2 = En[
            (En.learner_id == lid)
            & (En.status.isin(["Active", "Paused"]))
        ]

        if len(e2):

            nl = E.get_next_lesson(
                int(e2.iloc[0].enrollment_id)
            )

            st.subheader("Next-best lesson")

            st.write(
                nl["title"] if nl else "Course complete"
            )


# =========================================================
# 9. LEARNING ASSISTANT
# =========================================================

if "Learning Assistant" in tabs:

    with tabs["Learning Assistant"]:

        st.caption("Ingest first: python rag.py ingest")

        cid = course_pick("rag")

        q = st.text_input(
            "Ask about the course material"
        )

        if q:

            with st.spinner("Searching..."):

                res = rag.ask(q, cid)

            st.write(res["answer"])

            st.write(
                "Sources:",
                res["sources"]
            )


# =========================================================
# 10. DISCUSSION
# =========================================================

if "Discussion" in tabs:

    with tabs["Discussion"]:

        cid = course_pick("disc")

        ds = T("discussion_posts")

        ds = ds[ds.course_id == cid]

        st.dataframe(
            ds.sort_values(
                "upvotes",
                ascending=False
            ).head(20)
        )

        if st.button("Summarize discussion"):

            st.write(
                genai.discussion_summary(
                    str(cid),
                    ds.text.tolist()
                )
            )


# =========================================================
# 11. CERTIFICATES - CORRECTED
# =========================================================

if "Certificates" in tabs:

    with tabs["Certificates"]:

        ce = T("certificates")

        st.dataframe(
            ce[ce.learner_id == uid]
            if role == "Learner"
            else ce.tail(200)
        )

        code = st.text_input(
            "Verify code (e.g. CERT-00000001)"
        )

        if code:

            st.json(certs.verify(code))

        cid_ = st.number_input(
            "Download PDF for certificate ID",
            1,
            int(ce.cert_id.max()),
            1
        )

        try:

            st.download_button(
                "Download PDF",
                certs.make_pdf(int(cid_)),
                f"cert_{cid_}.pdf"
            )

        except Exception as ex:

            st.error(
                f"Certificate PDF failed (corrupt or missing record): {ex}"
            )

        if rw and role != "Auditor":

            ei = st.number_input(
                "Enrollment ID to evaluate for certificate",
                1,
                int(En.enrollment_id.max()),
                1
            )

            if st.button("Check and issue"):

                row, why = certs.issue(E, int(ei))

                if row:

                    st.success(
                        f"Issued {row['verification_code']}"
                    )

                else:

                    st.warning(why)


# =========================================================
# 12. ANALYTICS
# =========================================================

if "Analytics" in tabs:

    with tabs["Analytics"]:

        r = sc_en.merge(
            C[
                [
                    "course_id",
                    "title",
                    "category"
                ]
            ],
            on="course_id"
        )

        st.plotly_chart(
            px.bar(
                r.groupby("title")
                .size()
                .nlargest(10)
                .reset_index(name="enrollments"),
                x="title",
                y="enrollments",
                title="Course popularity"
            ),
            width="stretch",
            theme=None
        )

        st.plotly_chart(
            px.histogram(
                r,
                x="status",
                color="category",
                title="Status by category"
            ),
            width="stretch",
            theme=None
        )

        try:

            rk = pd.read_csv(
                O / "dropout_risk.csv"
            )

            st.write(
                "Learners flagged (risk >= 0.6):",
                int(rk.flag_intervention.sum())
            )

            st.dataframe(
                rk[rk.flag_intervention].head(50)
            )

            st.dataframe(
                pd.read_csv(
                    O / "shap_global_dropout.csv"
                )
            )

        except FileNotFoundError:

            st.info(
                "Run python ml.py to train models and create dropout_risk.csv"
            )


# =========================================================
# 13. REPORTS
# =========================================================

if "Reports" in tabs:

    with tabs["Reports"]:

        lid = (
            int(uid)
            if role == "Learner"
            else st.number_input(
                "Learner ID",
                1,
                10000,
                1,
                key="rp"
            )
        )

        mine = En[En.learner_id == lid]

        facts = {
            "enrollments": len(mine),

            "completed": int(
                (mine.status == "Completed").sum()
            ),

            "avg_final_score": round(
                mine.final_score.mean(),
                1
            ),
        }

        if st.button("Progress report (GenAI)"):

            st.write(
                genai.progress_report(
                    f"learner_{lid}",
                    facts
                )
            )

        if len(mine):

            ar = mine[mine.status == "Active"]

            cr = int(
                (ar if len(ar) else mine).iloc[0].course_id
            )

            hrs = st.slider(
                "Hours per week",
                2,
                20,
                6
            )

            if st.button("Study plan (GenAI)"):

                st.write(
                    genai.study_plan(
                        f"learner_{lid}",
                        f"course_{cr}",
                        f"{facts['completed']}/{len(mine)} courses",
                        hrs,
                        "quizzes below 60",
                        [
                            x
                            for x in E.course_lessons(cr).title.head(4)
                        ]
                    )
                )

        st.download_button(
            "Export enrollments CSV",
            mine.to_csv(index=False),
            f"enrollments_{lid}.csv"
        )


# =========================================================
# 14. ADMIN
# =========================================================

if "Admin" in tabs:

    with tabs["Admin"]:

        st.subheader("RBAC matrix")

        st.dataframe(
            pd.DataFrame(
                {
                    r: [t in RBAC[r] for t in ALL]
                    for r in RBAC
                },
                index=ALL
            )
        )

        st.subheader("Prerequisite graph")

        st.write(
            f"DAG valid: {len(E.g.edges)} edges, "
            f"{E.g.number_of_nodes()} courses"
        )

        if role == "Admin":

            if st.button("Retrain models (python ml.py)"):

                try:

                    m = ml.train_all()

                    st.json(m)

                except Exception as ex:

                    st.error(f"Retrain failed: {ex}")

            if st.button("Write progress snapshots"):

                st.write(
                    E.snapshots(),
                    "snapshots saved to output/progress_snapshots.csv"
                )

        for f in ("audit_log.csv", "genai_log.csv"):

            if (LG / f).exists():

                st.write(f)

                st.dataframe(
                    pd.read_csv(LG / f).tail(20)
                )


# =========================================================
# 15. SIMULATOR
# =========================================================

if "Simulator" in tabs:

    with tabs["Simulator"]:

        try:

            clf, F = models()

        except Exception:

            st.info("Run python ml.py first.")

            st.stop()

        st.subheader("What-If simulator")

        a, b, c_, d = st.columns(4)

        hrs = a.slider(
            "Study hours / week",
            1,
            20,
            5
        )

        dif = b.slider(
            "Course difficulty (0-2)",
            0,
            2,
            1
        )

        thr = c_.slider(
            "Quiz pass threshold",
            40,
            90,
            60
        )

        pq = d.slider(
            "Prerequisite strictness",
            0,
            2,
            1
        )

        X = F.sample(
            min(3000, len(F)),
            random_state=2
        )

        def sim(X, hrs, dif, thr, pq):

            Z = X[ml.DROP_F].copy()

            Z["avg_time_per_lesson"] *= hrs / 5

            Z["course_difficulty"] = dif

            Z["quiz_fail_count"] = (
                (Z.quiz_avg_score < thr)
                * (1 + Z.quiz_fail_count)
            )

            Z["prior_courses_completed"] += pq - 1

            dr = clf.predict_proba(Z)[:, 1].mean()

            return {
                "dropout": dr,

                "completion": 1 - dr,

                "score": float(
                    np.clip(
                        X.quiz_avg.mean()
                        * (0.9 + 0.02 * hrs)
                        - 4 * (dif - 1),
                        0,
                        100
                    )
                ),
            }

        base = sim(X, 5, 1, 60, 1)

        new = sim(X, hrs, dif, thr, pq)

        k = st.columns(3)

        k[0].metric(
            "Completion",
            f"{new['completion']:.1%}",
            f"{new['completion']-base['completion']:+.1%}"
        )

        k[1].metric(
            "Dropout",
            f"{new['dropout']:.1%}",
            f"{new['dropout']-base['dropout']:+.1%}"
        )

        k[2].metric(
            "Avg score",
            f"{new['score']:.1f}",
            f"{new['score']-base['score']:+.1f}"
        )

        if st.button("Explain scenario (GenAI)"):

            st.write(
                genai.whatif_explain(base, new)
            )

        st.subheader(
            "Live simulator: enroll -> next lesson -> "
            "RAG answer -> quiz -> progress -> dropout risk"
        )

        sl = st.number_input(
            "Learner",
            1,
            10000,
            1,
            key="sl"
        )

        sc = st.selectbox(
            "Course",
            C.course_id,
            key="scs"
        )

        sq = st.text_input(
            "Question for the assistant",
            "What is covered in this course?"
        )

        if st.button("Run live simulation"):

            r = E.enroll(
                int(sl),
                int(sc),
                "Assigned",
                "simulator"
            )

            st.write("1. Enrollment:", r)

            if r.get("enrollment_id"):

                eid = r["enrollment_id"]

                nl = E.get_next_lesson(eid)

                st.write(
                    "2. Recommended next lesson:",
                    nl["title"]
                )

                st.write(
                    "3. RAG answer:",
                    rag.ask(sq, int(sc))["answer"]
                )

                st.write(
                    "4. GenAI quiz:",
                    genai.gen_quiz(
                        nl["content_text"],
                        int(nl["lesson_id"])
                    )
                )

                E.access_lesson(
                    eid,
                    nl["lesson_id"]
                )

                st.write(
                    "5. Progress:",
                    E.complete_lesson(
                        eid,
                        nl["lesson_id"],
                        float(nl["duration_min"])
                    )
                )

                # =========================================
                # CORRECTED LEARNER-SPECIFIC DROPOUT RISK
                # =========================================

                learner_data = F[
                    F["learner_id"] == int(sl)
                ]

                if not learner_data.empty:

                    risk = clf.predict_proba(
                        learner_data[ml.DROP_F]
                    )[:, 1].mean()

                    st.write(
                        f"6. Learner-specific dropout risk: {risk:.2%}"
                    )

                else:

                    st.warning(
                        "No historical data available for this learner."
                    )


# END OF APP.PY