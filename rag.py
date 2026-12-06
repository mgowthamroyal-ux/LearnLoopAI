"""RAG learning assistant: lesson text -> ChromaDB (800 char chunks, 150 overlap)
-> MMR retrieval (fetch_k=10, k=4) -> chat model (temp 0.2) with citations."""
import os
import numpy as np
from common import *

SYS = (
    "You are a learning assistant. Answer ONLY using the course content below. "
    "Cite sources as [Course Name, Module, Lesson, timestamp]. "
    "If not in context, say I_DONT_KNOW. "
    "Encourage the learner to ask the instructor for help if unclear. "
    "Do not provide answers to quiz questions directly - guide the learner."
)


def _col():
    import chromadb
    from chromadb.utils import embedding_functions as ef
    try:
        fn = ef.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
    except Exception:
        fn = ef.DefaultEmbeddingFunction()
    client = chromadb.PersistentClient(path=str(ROOT / "chroma_db"))
    return client.get_or_create_collection(
        "lms", embedding_function=fn, metadata={"hnsw:space": "cosine"})


def chunks(t, size=800, ov=150):
    return [t[i:i + size] for i in range(0, max(len(t), 1), size - ov)]


def ingest(max_lessons=None):
    l = load("lessons")
    c = load("courses").set_index("course_id")
    if max_lessons:
        l = l.head(max_lessons)
    col = _col()
    ids, docs, meta = [], [], []
    for r in l.itertuples():
        sec = r.order * 90
        ts = f"{sec // 60:02d}:{sec % 60:02d}" if r.type == "Video" else "n/a"
        for i, ch in enumerate(chunks(r.content_text)):
            ids.append(f"{r.lesson_id}-{i}")
            docs.append(ch)
            meta.append({
                "course_id": int(r.course_id), "module_id": int(r.module_id),
                "lesson_id": int(r.lesson_id), "timestamp": ts,
                "content_type": r.type, "difficulty": c.loc[r.course_id, "level"],
                "course_name": c.loc[r.course_id, "title"], "lesson_title": r.title})
    for i in range(0, len(ids), 500):
        col.upsert(ids=ids[i:i + 500], documents=docs[i:i + 500],
                   metadatas=meta[i:i + 500])
    audit("rag_ingest", chunks=len(ids))
    return len(ids)


def _cos(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def mmr(q, embs, k=4, lam=0.5):
    q, embs = np.asarray(q), np.asarray(embs)
    sims = [_cos(e, q) for e in embs]
    sel = [int(np.argmax(sims))]
    while len(sel) < min(k, len(embs)):
        rest = [i for i in range(len(embs)) if i not in sel]
        scores = []
        for i in rest:
            red = max(_cos(embs[i], embs[j]) for j in sel)
            scores.append(lam * sims[i] - (1 - lam) * red)
        sel.append(rest[int(np.argmax(scores))])
    return sel


def ask(question, course_id=None):
    try:
        col = _col()
        assert col.count() > 0, "Index is empty. Run: python rag.py ingest"
    except Exception as ex:
        return {"answer": f"Knowledge base unavailable: {ex}", "sources": []}
    where = {"course_id": int(course_id)} if course_id else None
    r = col.query(query_texts=[question], n_results=10, where=where,
                  include=["documents", "metadatas", "embeddings"])
    if not r["documents"][0]:
        return {"answer": "I_DONT_KNOW. Please ask your instructor.", "sources": []}
    qe = col._embedding_function([question])[0]
    sel = mmr(qe, r["embeddings"][0])
    docs = [r["documents"][0][i] for i in sel]
    mt = [r["metadatas"][0][i] for i in sel]
    src = [f"[{m['course_name']}, Module {m['module_id']}, "
           f"Lesson {m['lesson_id']} ({m['lesson_title']}), {m['timestamp']}]"
           for m in mt]
    ctx = "\n\n".join(f"{s}\n{d}" for s, d in zip(src, docs))
    prompt = f"{SYS}\n\nCOURSE CONTENT:\n{ctx}\n\nQUESTION: {question}"
    try:
        ans = make_llm(0.2).invoke(prompt).content
    except Exception as ex:
        ans = f"[LLM unavailable: {ex}] Closest course material: {docs[0]} {src[0]}"
    log_csv("../output/learning_assistant_log.csv", "query", q=question, sources=src)
    return {"answer": ans, "sources": src, "docs": docs}


def evaluate(n=40):
    cap = int(os.getenv("MAX_LESSONS", "1000"))
    l = load("lessons").head(cap).sample(n, random_state=7)
    ok = cite = strict = 0
    for r in l.itertuples():
        fact = r.content_text.split(". ")[1].strip().rstrip(".")
        res = ask(f"Explain this idea from the course: {fact}", r.course_id)
        ok += "I_DONT_KNOW" not in res["answer"]
        cite += any(fact in d for d in res.get("docs", []))
        strict += any(f"Lesson {r.lesson_id} " in s for s in res["sources"])
    m = {
        "rag_grounded_accuracy": ok / n,
        "citation_correctness": cite / n,
        "strict_lesson_id_match": strict / n,
    }
    print(m)
    return m


if __name__ == "__main__":
    import sys
    a = sys.argv[1] if len(sys.argv) > 1 else "ingest"
    if a == "ingest":
        print(ingest(int(os.getenv("MAX_LESSONS", "1000"))))
    else:
        evaluate()