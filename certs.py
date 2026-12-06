import io, pandas as pd, json
from common import *
def eligible(eng, eid):
    nl = eng.get_next_lesson(eid); at = load("attempts"); at = at[at.enrollment_id == eid]
    if nl is not None: return False, "Not all lessons completed"
    if at.empty: return False, "No assessments attempted"
    best = at.groupby("assessment_id").score.max()
    return (best >= 60).all(), "OK" if (best >= 60).all() else "Failed assessment(s): " + ", ".join(map(str, best[best < 60].index[:5]))
def issue(eng, eid):
    ok, why = eligible(eng, eid)
    if not ok: return None, why
    r = eng.enr[eng.enr.enrollment_id == eid].iloc[0]; c = load("certificates"); code = f"CERT-{len(c)+1:08d}"; now = pd.Timestamp.now()
    row = {"cert_id": len(c) + 1, "learner_id": r.learner_id, "course_id": r.course_id, "issued_at": now, "verification_code": code, "expires_at": now + pd.Timedelta(days=730)}
    pd.concat([c, pd.DataFrame([row])]).to_csv(D / "certificates.csv", index=False); audit("certificate_issued", **{k: str(v) for k, v in row.items()}); return row, "Issued"
def verify(code):
    c = load("certificates"); r = c[c.verification_code == code.strip()]; audit("certificate_verification", code=code)
    if r.empty: return {"valid": False, "reason": "Certificate not found or corrupt code"}
    r = r.iloc[0]; exp = pd.to_datetime(r.expires_at)
    return {"valid": exp > pd.Timestamp.now(), "reason": "Valid" if exp > pd.Timestamp.now() else f"Expired on {exp.date()}", "learner_id": int(r.learner_id), "course_id": int(r.course_id)}
def make_pdf(cert_id, base_url="https://lms.example.com/verify/"):
    from reportlab.lib.pagesizes import landscape, A4; from reportlab.pdfgen import canvas; from reportlab.graphics.barcode import qr; from reportlab.graphics.shapes import Drawing; from reportlab.graphics import renderPDF
    c = load("certificates"); r = c[c.cert_id == cert_id]
    if r.empty: raise ValueError("Certificate not found")
    r = r.iloc[0]; name = load("learners").set_index("learner_id").name.get(r.learner_id, "Learner"); cn = load("courses").set_index("course_id").title.get(r.course_id, "Course")
    buf = io.BytesIO(); W, H = landscape(A4); p = canvas.Canvas(buf, pagesize=(W, H)); p.setFont("Times-Bold", 34); p.drawCentredString(W / 2, H - 120, "Certificate of Completion")
    p.setFont("Times-Roman", 18); p.drawCentredString(W / 2, H - 190, "This certifies that"); p.setFont("Times-Bold", 28); p.drawCentredString(W / 2, H - 235, str(name))
    p.setFont("Times-Roman", 18); p.drawCentredString(W / 2, H - 275, f"has completed {cn}"); p.drawCentredString(W / 2, H - 305, f"Completion date: {str(r.issued_at)[:10]}   |   Code: {r.verification_code}")
    p.setFont("Times-Italic", 16); p.drawString(80, 90, "Instructor signature: ____________________")
    w = qr.QrCodeWidget(base_url + r.verification_code); b = w.getBounds(); d = Drawing(90, 90, transform=[90 / (b[2] - b[0]), 0, 0, 90 / (b[3] - b[1]), 0, 0]); d.add(w); renderPDF.draw(d, p, W - 170, 60)
    p.save(); (O / "certificates").mkdir(exist_ok=True); (O / "certificates" / f"{r.cert_id}.pdf").write_bytes(buf.getvalue()); return buf.getvalue()
