"""GenAI features (LangChain chat model). Every call is logged to logs/genai_log.csv."""
import os, json, re
from common import *


GUARD = (
    "\n\nUse ONLY the information provided above. Do not invent numbers, dates, "
    "percentages, survey results or causes. If something is not provided, "
    "write that it is not available."
)


def ask(name, prompt, temp, fallback):
    try:
        import streamlit as st
        with st.spinner("Gemini is thinking... please wait"):
            out = make_llm(temp).invoke(prompt + GUARD).content
        ok = True
    except Exception as ex:
        out = f"[LLM unavailable: {type(ex).__name__}: {ex}]\n\n(Offline fallback)\n{fallback}"
        ok = False
    log_csv("genai_log.csv", name, ok=ok, temperature=temp,
            prompt=prompt[:300], output=out[:500])
    return out


def _save(folder, fname, text):
    d = O / folder
    d.mkdir(exist_ok=True)
    (d / fname.replace(" ", "_")).write_text(text, encoding="utf-8")


def gen_quiz(text, lesson_id):
    p = (
        "Generate 5 quiz questions from this lesson content: " + text + ". "
        "Include: (1) 3 MCQs with 4 options + correct answer; (2) 1 True/False; "
        "(3) 1 short-answer with expected answer + rubric. "
        "Each question must test a DIFFERENT learning objective. "
        "Return JSON: {questions: [{type, text, options, answer, explanation, "
        "difficulty, learning_objective}]}. Return only JSON."
    )
    fb = json.dumps({"questions": [{
        "type": "TrueFalse",
        "text": "The lesson text is the source of truth for this quiz.",
        "options": ["True", "False"], "answer": "True",
        "explanation": "Offline fallback.", "difficulty": "easy",
        "learning_objective": "recall"}]})
    raw = ask("quiz", p, 0.4, fb)
    m = re.search(r"\{.*\}", raw, re.S)
    try:
        q = json.loads(m.group(0))
    except Exception:
        q = json.loads(fb)
    _save("generated_quizzes", f"{lesson_id}.json", json.dumps(q, indent=1))
    return q


def module_summary(module_id, title, lessons):
    p = (
        f"Write a module summary (200-300 words) for {title} covering {lessons}. "
        "Include: (1) What will be learned; (2) Key concepts; "
        "(3) Real-world applications; (4) How it connects to next module."
    )
    t = ask("module_summary", p, 0.3, f"{title}: covers {str(lessons)[:300]}")
    _save("module_summaries", f"{module_id}.md", t)
    return t


def study_plan(learner, course, progress_pct, hours, weak, nxt):
    p = (
        f"Generate a personalized 4-week study plan for {learner} taking {course}. "
        f"Inputs: current progress {progress_pct}, available hours/week {hours}, "
        f"weak areas {weak}, next lessons {nxt}. "
        "Include: (1) Weekly goals; (2) Lessons per week; (3) Practice exercises; "
        "(4) Milestones; (5) Estimated completion date. Length: 250-350 words."
    )
    fb = f"Week 1-4: study {hours} h/week, cover lessons {nxt}, revise {weak}."
    t = ask("study_plan", p, 0.3, fb)
    _save("study_plans", f"{learner}_{course}.md", t)
    return t


def progress_report(learner, facts):
    p = (
        f"Write a progress report for {learner}: "
        "(1) Courses in progress + completed; (2) Progress percent; "
        "(3) Strengths (high quiz scores); (4) Improvement areas (low quiz scores); "
        "(5) Recommended next actions (courses + practice); "
        "(6) Certificate progress. Length: 300-400 words. "
        f"Facts: {facts}"
    )
    t = ask("progress_report", p, 0.3, str(facts))
    _save("progress_reports", f"{learner}.md", t)
    return t


def discussion_summary(course, posts):
    if not len(posts):
        return "No discussion posts yet for this course. Encourage learners to ask questions."
    joined = " | ".join(posts[:80])
    p = (
        f"Summarize discussion for {course}: (1) Top 5 questions asked; "
        "(2) Top 5 answers; (3) Common confusion areas; "
        "(4) Suggested FAQ additions; (5) Instructor action items. "
        f"Length: 300-400 words. Posts: {joined}"
    )
    t = ask("discussion_summary", p, 0.3, f"{len(posts)} posts. Sample: {posts[:3]}")
    _save("discussion_summaries", f"{course}.md", t)
    return t


def analytics_narrative(stats):
    p = (
        "Generate a monthly LMS analytics narrative (500 words) for the admin: "
        "(1) Enrollment volume + trend; (2) Completion rate; "
        "(3) Dropout rate + top reasons; (4) Course popularity; "
        "(5) Learner engagement (time spent, quiz attempts); "
        "(6) Certificate issuance; (7) Top feedback themes; "
        "(8) 3 recommended actions. Cite specific numbers. "
        f"Data: {stats}"
    )
    return ask("analytics_narrative", p, 0.3, str(stats))


def whatif_explain(base, new):
    p = (
        f"This scenario predicts: completion {new['completion']:.1%} "
        f"(was {base['completion']:.1%}), dropout {new['dropout']:.1%} "
        f"(was {base['dropout']:.1%}), average score {new['score']:.1f} "
        f"(was {base['score']:.1f}). Explain in 3 sentences for a manager."
    )
    fb = f"Completion {base['completion']:.1%} -> {new['completion']:.1%}."
    return ask("whatif", p, 0.3, fb)