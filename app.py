import os, re, json, sqlite3, hashlib
from datetime import datetime
from difflib import SequenceMatcher

import pandas as pd
import streamlit as st

DB_PATH = os.getenv("VENDOR_DB_PATH", "vendor_onboarding.db")
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(page_title="Vendor Onboarding | AI Ops", page_icon="🧾", layout="wide")

# -------------------- Persistence --------------------
def db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("""CREATE TABLE IF NOT EXISTS vendors (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created_at TEXT, vendor_name TEXT, country TEXT, gstin TEXT, pan TEXT,
        bank_account TEXT, bank_name TEXT, email TEXT, document_name TEXT,
        document_hash TEXT, extracted_json TEXT, status TEXT, risk_level TEXT,
        reasons TEXT, follow_up TEXT
    )""")
    conn.execute("""CREATE TABLE IF NOT EXISTS audit (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        vendor_id INTEGER, timestamp TEXT, event TEXT, detail TEXT
    )""")
    conn.commit()
    return conn

def log_event(conn, vendor_id, event, detail):
    conn.execute("INSERT INTO audit(vendor_id,timestamp,event,detail) VALUES(?,?,?,?)",
                 (vendor_id, datetime.now().isoformat(timespec="seconds"), event, detail))
    conn.commit()

# -------------------- Extraction --------------------
def pdf_text(file_bytes):
    try:
        from pypdf import PdfReader
        import io
        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    except Exception:
        return ""

def ai_extract(text):
    """Optional LLM extraction. Falls back to a clearly labelled regex/manual path."""
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key and text.strip():
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            prompt = """Extract vendor onboarding fields from the supplied document.
Return ONLY valid JSON with keys: vendor_name, country, gstin, pan, bank_account,
bank_name, email. Use empty strings when unavailable. Do not infer missing values.
Document text:
""" + text[:14000]
            response = client.responses.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
                input=prompt
            )
            raw = response.output_text.strip()
            raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
            data = json.loads(raw)
            return {k: str(data.get(k, "") or "") for k in
                    ["vendor_name","country","gstin","pan","bank_account","bank_name","email"]}, "AI extraction"
        except Exception as e:
            st.warning(f"AI extraction unavailable; using text hints/manual entry. Details: {e}")
    # Conservative fallback: capture common labelled fields only.
    fields = ["vendor_name","country","gstin","pan","bank_account","bank_name","email"]
    data = {k: "" for k in fields}
    patterns = {
        "vendor_name": r"(?:legal\s+)?vendor\s+name|company\s+name",
        "country": r"country",
        "gstin": r"gstin|gst\s*in",
        "pan": r"\bpan\b",
        "bank_account": r"account\s+(?:number|no\.?)",
        "bank_name": r"bank\s+name",
        "email": r"email(?:\s+address)?"
    }
    for key, label in patterns.items():
        m = re.search(r"(?im)^\s*(?:" + label + r")\s*[:\-]\s*(.+?)\s*$", text)
        if m:
            data[key] = m.group(1).strip()
    return data, "Text extraction / manual verification"

# -------------------- Validation --------------------
def clean(s):
    return re.sub(r"\s+", " ", str(s or "")).strip()

def valid_gstin(value):
    value = re.sub(r"\s", "", value.upper())
    # Format check only; this does NOT verify GST registration against government records.
    return bool(re.fullmatch(r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]", value))

def valid_pan(value):
    return bool(re.fullmatch(r"[A-Z]{5}\d{4}[A-Z]", re.sub(r"\s", "", value.upper())))

def validate(data, conn, document_hash):
    hard, warnings, passed = [], [], []
    name = clean(data.get("vendor_name"))
    gstin = re.sub(r"\s", "", clean(data.get("gstin")).upper())
    pan = re.sub(r"\s", "", clean(data.get("pan")).upper())
    bank = re.sub(r"\s", "", clean(data.get("bank_account")))
    email = clean(data.get("email"))

    required = ["vendor_name", "gstin", "pan", "bank_account", "bank_name", "email"]
    missing = [k for k in required if not clean(data.get(k))]
    if missing:
        warnings.append("Missing required information: " + ", ".join(missing))
    else:
        passed.append("All required fields are present")

    if gstin:
        if valid_gstin(gstin): passed.append("GSTIN format is valid")
        else: hard.append("GSTIN format is invalid")
    if pan:
        if valid_pan(pan): passed.append("PAN format is valid")
        else: hard.append("PAN format is invalid")

    if email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        warnings.append("Email address format needs review")
    elif email:
        passed.append("Email format is valid")

    if bank and not bank.isdigit():
        warnings.append("Bank account number contains non-numeric characters; verify manually")

    # Duplicate checks against previously submitted records.
    rows = conn.execute("SELECT id,vendor_name,gstin,bank_account,document_hash FROM vendors").fetchall()
    for row in rows:
        if document_hash and row["document_hash"] == document_hash:
            hard.append(f"Duplicate document detected (matches submission #{row['id']})")
            break
        if gstin and row["gstin"] and gstin == row["gstin"]:
            hard.append(f"Duplicate GSTIN detected (matches submission #{row['id']})")
            break
        if bank and row["bank_account"] and bank == re.sub(r"\s", "", row["bank_account"]):
            warnings.append(f"Bank account already appears in submission #{row['id']}; investigate ownership")
            break

    # Name consistency is a screening signal, not proof of fraud.
    bank_name = clean(data.get("bank_name"))
    if name and bank_name:
        similarity = SequenceMatcher(None, name.lower(), bank_name.lower()).ratio()
        if similarity < 0.45:
            warnings.append("Vendor legal name and bank account name appear inconsistent; manual verification required")
        else:
            passed.append("Vendor name and bank account name are broadly consistent")

    if hard:
        status, risk = "Rejected", "High"
    elif warnings:
        status, risk = "Pending", "Medium"
    else:
        status, risk = "Approved", "Low"
    return status, risk, passed, warnings, hard

def make_follow_up(status, warnings, hard):
    if status == "Approved":
        return "Your vendor registration has passed the configured checks and is approved for the next onboarding stage."
    issues = warnings + hard
    if status == "Rejected":
        return "Your submission could not be approved because: " + "; ".join(issues) + ". Please contact the procurement team for clarification."
    return "Your vendor registration is pending review. Please provide or clarify: " + "; ".join(issues) + "."

# -------------------- UI --------------------
st.title("🧾 Vendor Onboarding Automation")
st.caption("AI-assisted extraction • deterministic checks • explainable decisions • audit trail")
with st.sidebar:
    st.header("System configuration")
    st.write("**AI extraction:** " + ("Enabled (API key detected)" if os.getenv("OPENAI_API_KEY") else "Optional — manual/text fallback active"))
    st.write("**Storage:** Local SQLite database")
    st.info("This is a prototype. It does not query GST, PAN, bank, sanctions or government registries.")

tab1, tab2, tab3 = st.tabs(["➕ New submission", "📊 Operations dashboard", "🧪 Demo scenarios"])

with tab1:
    st.subheader("1. Upload vendor documents")
    uploaded = st.file_uploader("Upload a vendor registration PDF", type=["pdf"])
    extracted_text = ""
    doc_hash = ""
    if uploaded:
        b = uploaded.getvalue()
        doc_hash = hashlib.sha256(b).hexdigest()
        extracted_text = pdf_text(b)
        if extracted_text:
            st.success(f"PDF received: {uploaded.name} — text layer detected.")
        else:
            st.warning("No selectable text found. This may be a scanned PDF; enter the fields manually or configure OCR.")
    with st.expander("Document text preview", expanded=False):
        st.text(extracted_text[:5000] if extracted_text else "No extractable text.")
    initial, method = ai_extract(extracted_text)
    st.caption(f"Extraction route: {method}. Review every extracted field before processing.")
    with st.form("vendor_form"):
        c1, c2 = st.columns(2)
        with c1:
            vendor_name = st.text_input("Legal vendor / company name", initial.get("vendor_name",""))
            country = st.text_input("Country", initial.get("country","India"))
            gstin = st.text_input("GSTIN", initial.get("gstin",""))
            pan = st.text_input("PAN", initial.get("pan",""))
        with c2:
            bank_name = st.text_input("Bank account holder name", initial.get("bank_name",""))
            bank_account = st.text_input("Bank account number", initial.get("bank_account",""))
            email = st.text_input("Vendor contact email", initial.get("email",""))
        submitted = st.form_submit_button("Run onboarding checks", type="primary")
    if submitted:
        if not vendor_name.strip():
            st.error("Vendor legal name is required to create a submission.")
        else:
            conn = db()
            data = {"vendor_name":vendor_name,"country":country,"gstin":gstin,"pan":pan,
                    "bank_name":bank_name,"bank_account":bank_account,"email":email}
            status, risk, passed, warnings, hard = validate(data, conn, doc_hash)
            follow = make_follow_up(status, warnings, hard)
            cur = conn.execute("""INSERT INTO vendors
                (created_at,vendor_name,country,gstin,pan,bank_account,bank_name,email,
                 document_name,document_hash,extracted_json,status,risk_level,reasons,follow_up)
                 VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (datetime.now().isoformat(timespec="seconds"),vendor_name,country,gstin.upper(),pan.upper(),
                 bank_account,bank_name,email,uploaded.name if uploaded else "",
                 doc_hash,json.dumps(data),status,risk,json.dumps({"passed":passed,"warnings":warnings,"hard":hard}),follow))
            vid = cur.lastrowid
            conn.commit()
            log_event(conn,vid,"VALIDATION_COMPLETED",f"Status={status}; Risk={risk}")
            st.session_state["last_result"] = {"id":vid,"status":status,"risk":risk,"passed":passed,
                                                "warnings":warnings,"hard":hard,"follow":follow}
            conn.close()
    if "last_result" in st.session_state:
        r = st.session_state["last_result"]
        st.divider()
        st.subheader(f"Decision for submission #{r['id']}")
        color = {"Approved":"green","Pending":"orange","Rejected":"red"}[r["status"]]
        st.markdown(f"### :{color}[{r['status']}]  ·  {r['risk']} risk")
        a,b,c = st.columns(3)
        a.metric("Checks passed",len(r["passed"]))
        b.metric("Warnings",len(r["warnings"]))
        c.metric("Hard failures",len(r["hard"]))
        for heading, items in [("Passed checks",r["passed"]),("Warnings",r["warnings"]),("Hard failures",r["hard"])]:
            if items:
                st.markdown(f"**{heading}**")
                for item in items: st.write("• " + item)
        st.markdown("**Vendor communication draft**")
        st.info(r["follow"])
        st.caption("A human reviewer must verify all high-impact findings before an actual vendor decision.")

with tab2:
    st.subheader("Onboarding overview")
    conn = db()
    df = pd.read_sql_query("SELECT id,created_at,vendor_name,country,status,risk_level,gstin,email FROM vendors ORDER BY id DESC",conn)
    if df.empty:
        st.info("No submissions yet. Add a vendor or load demo scenarios.")
    else:
        m1,m2,m3,m4 = st.columns(4)
        m1.metric("Total submissions",len(df))
        m2.metric("Approved",int((df.status=="Approved").sum()))
        m3.metric("Pending",int((df.status=="Pending").sum()))
        m4.metric("Rejected",int((df.status=="Rejected").sum()))
        st.dataframe(df, use_container_width=True, hide_index=True)
        st.bar_chart(df["status"].value_counts())
                    selected = st.selectbox("Inspect submission", df["id"].tolist())
            row = conn.execute("SELECT * FROM vendors WHERE id=?", (int(selected),)).fetchone()

            if row:
                st.markdown(f"**Vendor:** {row['vendor_name']}  ·  **Decision:** {row['status']}")
                st.json(json.loads(row["reasons"]))
                st.markdown("**Follow-up draft**")
                st.write(row["follow_up"])

                audit = pd.read_sql_query(
                    "SELECT timestamp,event,detail FROM audit WHERE vendor_id=? ORDER BY id",
                    conn,
                    params=(int(selected),)
                )
                st.markdown("**Audit trail**")
                st.dataframe(audit, use_container_width=True, hide_index=True)
    conn.close()

with tab3:
    st.subheader("Prebuilt test scenarios")
    st.write("Use these to demonstrate the workflow's different outcomes. They are synthetic examples, not real vendor records.")
    scenarios = [
        {"Scenario":"Clean submission","Expected":"Approved","GSTIN":"29ABCDE1234F1Z5","PAN":"ABCDE1234F","Bank name":"Aster Components Pvt Ltd","Vendor":"Aster Components Pvt Ltd","Note":"All required fields present; formats valid; names consistent."},
        {"Scenario":"Missing documentation details","Expected":"Pending","GSTIN":"","PAN":"FGHIJ5678K","Bank name":"Bluepeak Logistics","Vendor":"Bluepeak Logistics","Note":"GSTIN missing; system requests clarification."},
        {"Scenario":"Invalid PAN format","Expected":"Rejected","GSTIN":"27ABCDE1234F1Z5","PAN":"12345","Bank name":"Crestline Tools","Vendor":"Crestline Tools","Note":"PAN format fails configured validation."},
        {"Scenario":"Bank name mismatch","Expected":"Pending","GSTIN":"29LMNOP1234Q1Z2","PAN":"LMNOP1234Q","Bank name":"Different Person","Vendor":"Delta Industrial Supplies","Note":"Potential account-holder mismatch is routed for manual review."}
    ]
    st.dataframe(pd.DataFrame(scenarios),use_container_width=True,hide_index=True)
    st.caption("To test these, copy the field values into the New submission tab. Reusing a GSTIN/document will also trigger duplicate checks.")

st.divider()
st.caption("Prototype limitations: GSTIN/PAN checks validate format only; no live government or bank verification. Decisions are configurable screening outcomes, not legal or compliance determinations.")
