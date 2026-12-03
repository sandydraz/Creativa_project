import os
import zipfile

model_path = "triage_model.joblib"
zip_path = "triage_model.zip"

if not os.path.exists(model_path) and os.path.exists(zip_path):
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(".")

import json
from datetime import datetime

import pandas as pd
import streamlit as st

import db
import triage_engine as eng

st.set_page_config(page_title="Triage Board", page_icon="🩺", layout="wide")
db.init()

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Public+Sans:wght@400;500;600;700;800&display=swap');
:root{--ink:#14202B;--mute:#5B6975;--line:#D9DFE5;--crit:#C8102E;--mod:#D98E04;--ok:#2E8B6E;--panel:#FFFFFF}
html,body,[class*="css"],.stApp{font-family:'Public Sans',sans-serif;color:var(--ink)}
.stApp{background:#EEF1F4}
h1,h2,h3{letter-spacing:-.02em;font-weight:700}
section[data-testid="stSidebar"]{background:#14202B}
section[data-testid="stSidebar"] *{color:#E8EDF2 !important}
.tag{background:var(--panel);border:1px solid var(--line);border-left:10px solid var(--crit);
  border-radius:4px;padding:14px 18px;margin-bottom:10px;display:grid;grid-template-columns:1fr auto;gap:4px 16px}
.tag.done{border-left-color:#9AA6B1;opacity:.6}
.tag .who{font-weight:700;font-size:1.05rem}
.tag .meta{color:var(--mute);font-size:.88rem}
.tag .cc{grid-column:1 / -1;font-size:.92rem}
.tag .prob{font-size:2rem;font-weight:800;color:var(--crit);text-align:right;font-variant-numeric:tabular-nums;line-height:1}
.tag.done .prob{color:#7C8791}
.tag .when{color:var(--mute);font-size:.8rem;text-align:right}
.stat{background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:12px 16px}
.stat b{font-size:1.9rem;font-variant-numeric:tabular-nums}
.stat span{display:block;color:var(--mute);font-size:.85rem}
.verdict{border-radius:4px;padding:20px 24px;color:#fff;margin:8px 0 14px}
.verdict h2{color:#fff;margin:0}
.verdict.critical{background:var(--crit)} .verdict.moderate{background:var(--mod)} .verdict.normal{background:var(--ok)}
.note{color:var(--mute);font-size:.82rem}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

try:
    eng.load_bundle()
except Exception as e:
    st.error(f"Model not loaded: {e}")
    st.stop()


def ago(iso):
    mins = int((datetime.now() - datetime.fromisoformat(iso)).total_seconds() // 60)
    if mins < 1: return "just now"
    if mins < 60: return f"{mins} min ago"
    if mins < 1440: return f"{mins // 60} h ago"
    return f"{mins // 1440} d ago"


def critical_card(p, show_actions=True):
    cls = "tag done" if p["handled"] else "tag"
    st.markdown(
        f"""<div class="{cls}"><div class="who">{p['name']}</div>
        <div class="prob">{p['critical_prob']*100:.0f}%</div>
        <div class="meta">{int(p['age']) if p['age'] is not None else '?'} y · {p['sex']} · #{p['id']}</div>
        <div class="when">{ago(p['created_at'])}</div>
        <div class="cc">{p['complaint'] or 'No complaint recorded'}</div></div>""",
        unsafe_allow_html=True)
    if show_actions:
        c1, c2, _ = st.columns([1, 1, 6])
        if p["handled"]:
            if c1.button("Reopen", key=f"re{p['id']}"):
                db.set_handled(p["id"], False); st.rerun()
        elif c1.button("Mark seen", key=f"h{p['id']}"):
            db.set_handled(p["id"], True); st.rerun()
        if c2.button("Delete", key=f"d{p['id']}"):
            db.delete_patient(p["id"]); st.rerun()


page = st.sidebar.radio("Triage Board", ["Critical cases", "Add patient", "All patients"], label_visibility="visible")
st.sidebar.caption("Academic prototype. Not for real clinical decisions.")

# ---------------------------------------------------------------- Critical cases
if page == "Critical cases":
    st.title("Critical cases")
    allp = db.list_patients()
    crit = [p for p in allp if p["is_critical"]]
    waiting = [p for p in crit if not p["handled"]]
    c = st.columns(4)
    for col, (n, lbl) in zip(c, [(len(waiting), "Critical, waiting"), (len(crit) - len(waiting), "Critical, seen"),
                                 (sum(p["label"] == "moderate" for p in allp), "Moderate"),
                                 (sum(p["label"] == "normal" for p in allp), "Normal")]):
        col.markdown(f'<div class="stat"><b>{n}</b><span>{lbl}</span></div>', unsafe_allow_html=True)
    st.write("")
    f1, f2 = st.columns([2, 3])
    order = f1.radio("Sort by", ["Most recent", "Highest probability"], horizontal=True)
    show_seen = f2.checkbox("Show cases already seen", value=False)
    items = crit if show_seen else waiting
    items = sorted(items, key=(lambda p: -p["critical_prob"]) if order == "Highest probability" else (lambda p: p["created_at"]), reverse=(order == "Most recent"))
    if not items:
        st.info("No critical cases waiting. Add a patient to see predictions here.")
    for p in items:
        critical_card(p)

# ---------------------------------------------------------------- Add patient
elif page == "Add patient":
    st.title("Add patient")
    cats = eng.category_options()
    hist_cols = eng.history_columns()
    hist_labels = {c: c.replace("hist_", "").replace("_", " ").upper() if len(c) < 12 else c.replace("hist_", "").replace("_", " ").capitalize() for c in hist_cols}
    diabetes_cols = {"hist_diabetes_t1", "hist_diabetes_t2", "hist_diabetes_unspec"}
    other_hist = [c for c in hist_cols if c not in diabetes_cols]

    with st.form("new_patient", clear_on_submit=False):
        st.subheader("Patient")
        a, b, c3 = st.columns([2, 1, 1])
        name = a.text_input("Name or ID", placeholder="e.g. Ahmed M.")
        age = b.number_input("Age (years)", 0, 120, None, step=1)
        sex = c3.selectbox("Sex", ["Male", "Female"], index=None)
        cc = st.text_input("Chief complaint", placeholder="e.g. chest pain shortness of breath")

        st.subheader("Vital signs")
        st.caption("Leave a field empty if it was not measured. The model handles missing values.")
        v = st.columns(4)
        temp = v[0].number_input("Temperature (°F)", 85.0, 110.0, None, step=0.1)
        hr = v[1].number_input("Heart rate (bpm)", 20, 250, None, step=1)
        rr = v[2].number_input("Respiratory rate (/min)", 4, 80, None, step=1)
        spo2 = v[3].number_input("SpO₂ (%)", 50, 100, None, step=1)
        v2 = st.columns(4)
        sbp = v2[0].number_input("Systolic BP (mmHg)", 40, 300, None, step=1)
        dbp = v2[1].number_input("Diastolic BP (mmHg)", 20, 200, None, step=1)
        pain = v2[2].number_input("Pain score (0–10)", 0, 10, None, step=1)
        hour = v2[3].number_input("Arrival hour (0–23)", 0, 23, None, step=1, help="Empty = current hour")

        st.subheader("Visit")
        w = st.columns(4)
        ems = w[0].selectbox("Arrived by ambulance", cats["ems_arrival"], index=None)
        episode = w[1].selectbox("Episode of care", cats["episode"], index=None)
        injury = w[2].selectbox("Injury or poisoning", cats["is_injury_poison"], index=None)
        seen72 = w[3].selectbox("Seen in last 72 h", ["No", "Yes"], index=None)

        st.subheader("Medical history")
        diabetes = st.checkbox("Diabetes")
        picks = st.multiselect("Other conditions", other_hist, format_func=lambda c: hist_labels[c])
        go = st.form_submit_button("Predict and save", type="primary")

    if go:
        if age is None or sex is None:
            st.error("Age and sex are required.")
        else:
            patient = {
                "age": age, "sex": sex, "chief_complaint_text": cc.strip() or None,
                "temp": temp, "heart_rate": hr, "resp_rate": rr, "spo2": spo2, "sys_bp": sbp, "dias_bp": dbp,
                "pain_score": pain, "arrival_hour": hour, "ems_arrival": ems, "episode": episode,
                "is_injury_poison": injury, "seen_last_72h": {"Yes": 1, "No": 0}.get(seen72),
            }
            if "hist_diabetes_unspec" in eng.load_bundle()["feature_columns"] or diabetes:
                patient["hist_diabetes_unspec"] = int(diabetes)
            for col in picks:
                patient[col] = 1
            try:
                res = eng.predict(patient)
            except Exception as e:
                st.error(f"Prediction failed: {e}")
            else:
                pid = db.add_patient(name.strip(), json.loads(json.dumps(patient, default=float)), res)
                label = res["label"]
                msg = {"critical": "Critical: needs immediate attention", "moderate": "Moderate", "normal": "Normal"}.get(label, label)
                st.markdown(f'<div class="verdict {label}"><h2>{msg}</h2>Critical probability {res["critical_probability"]*100:.1f}% '
                            f'(alert threshold {res["threshold_used"]*100:.1f}%) · saved as #{pid}</div>', unsafe_allow_html=True)
                st.bar_chart(pd.Series(res["probabilities"], name="probability"), horizontal=True)

# ---------------------------------------------------------------- All patients
else:
    st.title("All patients")
    allp = db.list_patients()
    if not allp:
        st.info("No patients yet. Use Add patient to create the first record.")
    else:
        df = pd.DataFrame(allp)
        df["critical_%"] = (df["critical_prob"] * 100).round(1)
        df["status"] = df.apply(lambda r: ("seen" if r["handled"] else "waiting") if r["is_critical"] else "", axis=1)
        flt = st.multiselect("Show", ["critical", "moderate", "normal"], default=["critical", "moderate", "normal"])
        out = df[df["label"].isin(flt)][["id", "created_at", "name", "age", "sex", "complaint", "label", "critical_%", "status"]]
        st.dataframe(out, hide_index=True, width='stretch')
        st.download_button("Download CSV", out.to_csv(index=False).encode("utf-8"), "patients.csv", "text/csv")
