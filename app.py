import os
import io
from pypdf import PdfReader
import re
import json
import sqlite3
import hashlib
from datetime import datetime
from difflib import SequenceMatcher

import pandas as pd
import streamlit as st


DB_PATH = os.getenv("VENDOR_DB_PATH", "vendor_onboarding.db")
UPLOAD_DIR = "uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

st.set_page_config(
    page_title="Vendor Onboarding | AI Ops",
    page_icon="🧾",
    layout="wide",
)


# -------------------- Persistence --------------------

def db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS vendors (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            created_at TEXT,
            vendor_name TEXT,
            country TEXT,
            gstin TEXT,
            pan TEXT,
            bank_account TEXT,
            bank_name TEXT,
            email TEXT,
            document_name TEXT,
            document_hash TEXT,
            extracted_json TEXT,
            status TEXT,
            risk_level TEXT,
            reasons TEXT,
            follow_up TEXT
        )
        """
    )

    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            vendor_id INTEGER,
            timestamp TEXT,
            event TEXT,
            detail TEXT
        )
        """
    )

    conn.commit()
    return conn


def log_event(conn, vendor_id, event, detail):
    conn.execute(
        """
        INSERT INTO audit (vendor_id, timestamp, event, detail)
        VALUES (?, ?, ?, ?)
        """,
        (
            vendor_id,
            datetime.now().isoformat(timespec="seconds"),
            event,
            detail,
        ),
    )
    conn.commit()


# -------------------- Extraction --------------------

def pdf_text(file_bytes):
    try:
        from pypdf import PdfReader
        import io

        reader = PdfReader(io.BytesIO(file_bytes))
        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    except Exception:
        return ""


def ai_extract(text):
    """Optional LLM extraction; falls back to conservative text/manual entry."""

    api_key = os.getenv("OPENAI_API_KEY")

    if api_key and text.strip():
        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)

            prompt = (
                "Extract vendor onboarding fields from the supplied document.\n"
                "Return ONLY valid JSON with keys: vendor_name, country, gstin, "
                "pan, bank_account, bank_name, email. Use empty strings when "
                "unavailable. Do not infer missing values.\n\n"
                "Document text:\n"
                + text[:14000]
            )

            response = client.responses.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"),
                input=prompt,
            )

            raw = response.output_text.strip()

            raw = re.sub(
                r"^```(?:json)?|```$",
                "",
                raw,
                flags=re.MULTILINE,
            ).strip()

            data = json.loads(raw)

            keys = [
                "vendor_name",
                "country",
                "gstin",
                "pan",
                "bank_account",
                "bank_name",
                "email",
            ]

            return {
                key: str(data.get(key, "") or "")
                for key in keys
            }, "AI extraction"

        except Exception as exc:
            st.warning(
                "AI extraction unavailable; using text hints/manual entry. "
                f"Details: {exc}"
            )

    # Conservative fallback: capture common labelled fields only.

    fields = [
        "vendor_name",
        "country",
        "gstin",
        "pan",
        "bank_account",
        "bank_name",
        "email",
    ]

    data = {key: "" for key in fields}

    patterns = {
        "vendor_name": r"(?:legal\s+)?vendor\s+name|company\s+name",
        "country": r"country",
        "gstin": r"gstin|gst\s*in",
        "pan": r"\bpan\b",
        "bank_account": r"account\s+(?:number|no\.?)",
        "bank_name": r"bank\s+name",
        "email": r"email(?:\s+address)?",
    }

    for key, label in patterns.items():
        match = re.search(
            r"(?im)^\s*(?:" + label + r")\s*[:\-]\s*(.+?)\s*$",
            text,
        )

        if match:
            data[key] = match.group(1).strip()

    return data, "Text extraction / manual verification"


# -------------------- Validation --------------------

def clean(value):
    return re.sub(
        r"\s+",
        " ",
        str(value or ""),
    ).strip()


def valid_gstin(value):
    value = re.sub(r"\s", "", value.upper())

    # Format check only; this does NOT verify GST registration.

    return bool(
        re.fullmatch(
            r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]",
            value,
        )
    )


def valid_pan(value):
    value = re.sub(r"\s", "", value.upper())

    return bool(
        re.fullmatch(
            r"[A-Z]{5}\d{4}[A-Z]",
            value,
        )
    )


def validate(data, conn, document_hash):

    hard = []
    warnings = []
    passed = []

    name = clean(data.get("vendor_name"))

    gstin = re.sub(
        r"\s",
        "",
        clean(data.get("gstin")).upper(),
    )

    pan = re.sub(
        r"\s",
        "",
        clean(data.get("pan")).upper(),
    )

    bank = re.sub(
        r"\s",
        "",
        clean(data.get("bank_account")),
    )

    email = clean(data.get("email"))

    required = [
        "vendor_name",
        "gstin",
        "pan",
        "bank_account",
        "bank_name",
        "email",
    ]

    missing = [
        key for key in required
        if not clean(data.get(key))
    ]

    if missing:
        warnings.append(
            "Missing required information: "
            + ", ".join(missing)
        )
    else:
        passed.append(
            "All required fields are present"
        )

    # GSTIN validation

    if gstin:
        if valid_gstin(gstin):
            passed.append(
                "GSTIN format is valid"
            )
        else:
            hard.append(
                "GSTIN format is invalid"
            )

    # PAN validation

    if pan:
        if valid_pan(pan):
            passed.append(
                "PAN format is valid"
            )
        else:
            hard.append(
                "PAN format is invalid"
            )

    # Email validation

    if email and not re.fullmatch(
        r"[^@\s]+@[^@\s]+\.[^@\s]+",
        email,
    ):
        warnings.append(
            "Email address format needs review"
        )

    elif email:
        passed.append(
            "Email format is valid"
        )

    # Bank account validation

    if bank and not bank.isdigit():
        warnings.append(
            "Bank account number contains non-numeric characters; "
            "verify manually"
        )

    # Duplicate checks against previously submitted records.

    rows = conn.execute(
        """
        SELECT id, vendor_name, gstin, bank_account, document_hash
        FROM vendors
        """
    ).fetchall()

    for existing in rows:

        if (
            document_hash
            and existing["document_hash"] == document_hash
        ):
            hard.append(
                "Duplicate document detected "
                f"(matches submission #{existing['id']})"
            )
            break

        if (
            gstin
            and existing["gstin"]
            and gstin == existing["gstin"]
        ):
            hard.append(
                "Duplicate GSTIN detected "
                f"(matches submission #{existing['id']})"
            )
            break

        if (
            bank
            and existing["bank_account"]
            and bank == re.sub(
                r"\s",
                "",
                existing["bank_account"],
            )
        ):
            warnings.append(
                "Bank account already appears in submission "
                f"#{existing['id']}; investigate ownership"
            )
            break

    # Name consistency is a screening signal, not proof of fraud.

    bank_name = clean(data.get("bank_name"))

    if name and bank_name:

        similarity = SequenceMatcher(
            None,
            name.lower(),
            bank_name.lower(),
        ).ratio()

        if similarity < 0.45:
            warnings.append(
                "Vendor legal name and bank account name appear "
                "inconsistent; manual verification required"
            )

        else:
            passed.append(
                "Vendor name and bank account name are broadly consistent"
            )

    # Decision engine

    if hard:
        status, risk = "Rejected", "High"

    elif warnings:
        status, risk = "Pending", "Medium"

    else:
        status, risk = "Approved", "Low"

    return status, risk, passed, warnings, hard


# -------------------- Follow-up Communication --------------------

def make_follow_up(status, warnings, hard):

    if status == "Approved":
        return (
            "Your vendor registration has passed the configured checks "
            "and is approved for the next onboarding stage."
        )

    issues = warnings + hard

    if status == "Rejected":
        return (
            "Your submission could not be approved because: "
            + "; ".join(issues)
            + ". Please contact the procurement team for clarification."
        )

    return (
        "Your vendor registration is pending review. Please provide or "
        "clarify: "
        + "; ".join(issues)
        + "."
    )


# -------------------- Main UI --------------------

st.title("🧾 Vendor Onboarding Automation")

st.caption(
    "AI-assisted extraction • deterministic checks • "
    "explainable decisions • audit trail"
)


# -------------------- Sidebar --------------------

with st.sidebar:

    st.header("System configuration")

    st.write(
        "**AI extraction:** "
        + (
            "Enabled (API key detected)"
            if os.getenv("OPENAI_API_KEY")
            else "Optional — manual/text fallback active"
        )
    )

    st.write(
        "**Storage:** SQLite database"
    )

    st.info(
        "Prototype limitation: this app does not query GST, PAN, bank, "
        "sanctions, or government registries."
    )


# -------------------- Navigation Tabs --------------------

tab1, tab2, tab3 = st.tabs(
    [
        "➕ New submission",
        "📊 Operations dashboard",
        "🧪 Demo scenarios",
    ]
)


# ============================================================
# TAB 1: NEW SUBMISSION
# ============================================================

# -------------------- MULTI-DOCUMENT UPLOAD --------------------

uploaded = st.file_uploader(
    "Upload vendor documents (multiple PDFs supported)",
    type=["pdf"],
    accept_multiple_files=True,
    help=(
        "Upload company registration, GST certificate, "
        "PAN card and cancelled cheque / bank proof."
    ),
)

extracted_text = ""
doc_hash = ""
uploaded_names = []
document_results = []

if uploaded:
    import hashlib

    combined_hash = hashlib.sha256()

    for file in uploaded:
        file_bytes = file.getvalue()

        uploaded_names.append(file.name)
        combined_hash.update(file_bytes)

        try:
            pdf_reader = PdfReader(io.BytesIO(file_bytes))

            pages_text = []
            for page in pdf_reader.pages:
                pages_text.append(page.extract_text() or "")

            file_text = "\n".join(pages_text)

            extracted_text += (
                f"\n\n--- DOCUMENT: {file.name} ---\n"
                f"{file_text}"
            )

            document_results.append({
                "filename": file.name,
                "status": (
                    "Text extracted"
                    if file_text.strip()
                    else "No readable text"
                ),
                "characters": len(file_text)
            })

        except Exception as e:
            document_results.append({
                "filename": file.name,
                "status": f"Extraction failed: {str(e)}",
                "characters": 0
            })

    doc_hash = combined_hash.hexdigest()

    st.success(f"{len(uploaded)} document(s) uploaded.")

    st.dataframe(
        pd.DataFrame(document_results),
        use_container_width=True,
        hide_index=True
    )
        if text_content.strip():

            combined_text.append(
                f"\nDOCUMENT TYPE: {document_type}\n"
                f"FILE NAME: {file.name}\n"
                f"{text_content}\n"
            )

            st.success(
                f"{document_type}: Text extracted successfully."
            )

        else:

            st.warning(
                f"{file.name}: No selectable text found. "
                "Manual verification or OCR is required."
            )

    extracted_text = "\n".join(combined_text)

    doc_hash = hashlib.sha256(
        "|".join(sorted(combined_hashes)).encode("utf-8")
    ).hexdigest()

    uploaded_names = ", ".join(uploaded_names)

    st.info(
        f"{len(uploaded)} document(s) uploaded successfully."
    )

    with st.expander("Document extraction preview"):

        for document in document_results:

            st.markdown(
                f"**{document['document_type']} — "
                f"{document['filename']}**"
            )

            st.text(
                document["text"][:3000]
                if document["text"]
                else "No extractable text."
            )

else:

    st.info(
        "Upload the vendor's supporting PDF documents to begin."
    )

# -------------------- END MULTI-DOCUMENT UPLOAD --------------------

    # Extract information

    initial, method = ai_extract(
        extracted_text
    )

    st.caption(
        f"Extraction route: {method}. "
        "Review every extracted field before processing."
    )

    # Vendor submission form

    with st.form("vendor_form"):

        col1, col2 = st.columns(2)

        with col1:

            vendor_name = st.text_input(
                "Legal vendor / company name",
                initial.get("vendor_name", ""),
            )

            country = st.text_input(
                "Country",
                initial.get("country", "India"),
            )

            gstin = st.text_input(
                "GSTIN",
                initial.get("gstin", ""),
            )

            pan = st.text_input(
                "PAN",
                initial.get("pan", ""),
            )

        with col2:

            bank_name = st.text_input(
                "Bank account holder name",
                initial.get("bank_name", ""),
            )

            bank_account = st.text_input(
                "Bank account number",
                initial.get("bank_account", ""),
            )

            email = st.text_input(
                "Vendor contact email",
                initial.get("email", ""),
            )

        submitted = st.form_submit_button(
            "Run onboarding checks",
            type="primary",
        )

    # Process submission

    if submitted:

        if not vendor_name.strip():

            st.error(
                "Vendor legal name is required to create a submission."
            )

        else:

            conn = db()

            data = {
                "vendor_name": vendor_name,
                "country": country,
                "gstin": gstin,
                "pan": pan,
                "bank_name": bank_name,
                "bank_account": bank_account,
                "email": email,
            }
        # Generate a combined hash for all uploaded documents
        document_hashes = [
            hashlib.sha256(file.getvalue()).hexdigest()
            for file in uploaded_files
        ]

        doc_hash = (
            hashlib.sha256("|".join(document_hashes).encode()).hexdigest()
            if document_hashes
            else None
        )
            status, risk, passed, warnings, hard = validate(
                data,
                conn,
                doc_hash,
            )

            follow_up = make_follow_up(
                status,
                warnings,
                hard,
            )

            cursor = conn.execute(
                """
                INSERT INTO vendors (
                    created_at,
                    vendor_name,
                    country,
                    gstin,
                    pan,
                    bank_account,
                    bank_name,
                    email,
                    document_name,
                    document_hash,
                    extracted_json,
                    status,
                    risk_level,
                    reasons,
                    follow_up
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    vendor_name,
                    country,
                    gstin.upper(),
                    pan.upper(),
                    bank_account,
                    bank_name,
                    email,
                    uploaded.name if uploaded else "",
                    doc_hash,
                    json.dumps(data),
                    status,
                    risk,
                    json.dumps(
                        {
                            "passed": passed,
                            "warnings": warnings,
                            "hard": hard,
                        }
                    ),
                    follow_up,
                ),
            )

            vendor_id = cursor.lastrowid

            conn.commit()

            log_event(
                conn,
                vendor_id,
                "VALIDATION_COMPLETED",
                f"Status={status}; Risk={risk}",
            )

            st.session_state["last_result"] = {
                "id": vendor_id,
                "status": status,
                "risk": risk,
                "passed": passed,
                "warnings": warnings,
                "hard": hard,
                "follow": follow_up,
            }

            conn.close()

    # Display decision

    if "last_result" in st.session_state:

        result = st.session_state["last_result"]

        st.divider()

        st.subheader(
            f"Decision for submission #{result['id']}"
        )

        status_color = {
            "Approved": "green",
            "Pending": "orange",
            "Rejected": "red",
        }[result["status"]]

        st.markdown(
            f"### :{status_color}[{result['status']}] "
            f" ·  {result['risk']} risk"
        )

        metric1, metric2, metric3 = st.columns(3)

        metric1.metric(
            "Checks passed",
            len(result["passed"]),
        )

        metric2.metric(
            "Warnings",
            len(result["warnings"]),
        )

        metric3.metric(
            "Hard failures",
            len(result["hard"]),
        )

        sections = [
            ("Passed checks", result["passed"]),
            ("Warnings", result["warnings"]),
            ("Hard failures", result["hard"]),
        ]

        for heading, items in sections:

            if items:

                st.markdown(
                    f"**{heading}**"
                )

                for item in items:
                    st.write("• " + item)

        st.markdown(
            "**Vendor communication draft**"
        )

        st.info(
            result["follow"]
        )

        st.caption(
            "A human reviewer must verify all high-impact findings "
            "before an actual vendor decision."
        )


# ============================================================
# TAB 2: OPERATIONS DASHBOARD
# ============================================================

with tab2:

    st.subheader(
        "Onboarding overview"
    )

    conn = db()

    df = pd.read_sql_query(
        """
        SELECT
            id,
            created_at,
            vendor_name,
            country,
            status,
            risk_level,
            gstin,
            email
        FROM vendors
        ORDER BY id DESC
        """,
        conn,
    )

    if df.empty:

        st.info(
            "No submissions yet. Add a vendor or use the demo scenarios."
        )

    else:

        metric1, metric2, metric3, metric4 = st.columns(4)

        metric1.metric(
            "Total submissions",
            len(df),
        )

        metric2.metric(
            "Approved",
            int((df["status"] == "Approved").sum()),
        )

        metric3.metric(
            "Pending",
            int((df["status"] == "Pending").sum()),
        )

        metric4.metric(
            "Rejected",
            int((df["status"] == "Rejected").sum()),
        )

        st.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
        )

        st.bar_chart(
            df["status"].value_counts()
        )

        # Select a submission

        selected = st.selectbox(
            "Inspect submission",
            df["id"].tolist(),
        )

        row = conn.execute(
            "SELECT * FROM vendors WHERE id = ?",
            (int(selected),),
        ).fetchone()

        if row:

            st.markdown(
                f"**Vendor:** {row['vendor_name']}  ·  "
                f"**Decision:** {row['status']}"
            )

            st.json(
                json.loads(row["reasons"])
            )

            st.markdown(
                "**Follow-up draft**"
            )

            st.write(
                row["follow_up"]
            )
            # -------------------- HUMAN REVIEW --------------------

            st.divider()
            st.markdown("### Human review")

            if row["status"] == "Pending":

                st.warning(
                    "This vendor requires manual verification before "
                    "onboarding can be completed."
                )

                with st.form(f"review_form_{selected}"):

                    reviewer_decision = st.radio(
                        "Select final reviewer decision",
                        ["Approve", "Reject"],
                        horizontal=True,
                    )

                    reviewer_name = st.text_input(
                        "Reviewer name",
                        placeholder="Enter reviewer name",
                    )

                    reviewer_reason = st.text_area(
                        "Review remarks / justification",
                        placeholder=(
                            "Explain why this vendor is being approved "
                            "or rejected. Mention the discrepancy checked."
                        ),
                    )

                    review_submitted = st.form_submit_button(
                        "Submit review decision",
                        type="primary",
                    )

                if review_submitted:

                    if not reviewer_name.strip():
                        st.error("Please enter the reviewer name.")

                    elif not reviewer_reason.strip():
                        st.error(
                            "Please provide a reason for the decision."
                        )

                    else:

                        new_status = (
                            "Approved"
                            if reviewer_decision == "Approve"
                            else "Rejected"
                        )

                        new_risk = (
                            "Reviewed"
                            if reviewer_decision == "Approve"
                            else "High"
                        )

                        # Preserve original validation findings.
                        try:
                            updated_reasons = json.loads(
                                row["reasons"] or "{}"
                            )
                        except (json.JSONDecodeError, TypeError):
                            updated_reasons = {}

                        updated_reasons["human_review"] = {
                            "reviewer": reviewer_name.strip(),
                            "decision": new_status,
                            "remarks": reviewer_reason.strip(),
                            "reviewed_at": datetime.now().isoformat(
                                timespec="seconds"
                            ),
                        }

                        if new_status == "Approved":
                            updated_follow_up = (
                                "Your vendor registration has been "
                                "approved following manual review. "
                                "The onboarding process may proceed "
                                "to the next stage."
                            )
                        else:
                            updated_follow_up = (
                                "Your vendor registration has been "
                                "rejected following manual review. "
                                "Reason: "
                                + reviewer_reason.strip()
                                + ". Please contact the procurement "
                                "team for clarification."
                            )

                        # Update vendor record.
                        conn.execute(
                            """
                            UPDATE vendors
                            SET status = ?,
                                risk_level = ?,
                                reasons = ?,
                                follow_up = ?
                            WHERE id = ?
                            """,
                            (
                                new_status,
                                new_risk,
                                json.dumps(updated_reasons),
                                updated_follow_up,
                                int(selected),
                            ),
                        )

                        conn.commit()

                        # Record the review in the audit trail.
                        log_event(
                            conn,
                            int(selected),
                            "HUMAN_REVIEW_DECISION",
                            (
                                f"Reviewer={reviewer_name.strip()}; "
                                f"Decision={new_status}; "
                                f"Remarks={reviewer_reason.strip()}"
                            ),
                        )

                        conn.close()

                        st.success(
                            f"Submission #{selected} has been "
                            f"{new_status.lower()} successfully."
                        )

                        st.rerun()

            else:

                st.success(
                    f"This submission has already been marked "
                    f"{row['status']}."
                )

                try:
                    review_data = json.loads(
                        row["reasons"] or "{}"
                    ).get("human_review")

                    if review_data:
                        st.markdown("**Previous reviewer decision**")
                        st.write(
                            f"Reviewer: {review_data.get('reviewer', '')}"
                        )
                        st.write(
                            f"Decision: {review_data.get('decision', '')}"
                        )
                        st.write(
                            f"Remarks: {review_data.get('remarks', '')}"
                        )
                        st.write(
                            f"Reviewed at: "
                            f"{review_data.get('reviewed_at', '')}"
                        )

                except (json.JSONDecodeError, TypeError):
                    pass

            # -------------------- END HUMAN REVIEW --------------------
            # Audit trail

            audit = pd.read_sql_query(
                """
                SELECT timestamp, event, detail
                FROM audit
                WHERE vendor_id = ?
                ORDER BY id
                """,
                conn,
                params=(int(selected),),
            )

            st.markdown(
                "**Audit trail**"
            )

            if audit.empty:

                st.info(
                    "No audit events recorded for this submission."
                )

            else:

                st.dataframe(
                    audit,
                    use_container_width=True,
                    hide_index=True,
                )

    conn.close()


# ============================================================
# TAB 3: DEMO SCENARIOS
# ============================================================

with tab3:

    st.subheader(
        "Prebuilt test scenarios"
    )

    st.write(
        "Use these synthetic examples to demonstrate different outcomes. "
        "They are not real vendor records."
    )

    scenarios = [

        {
            "Scenario": "Clean submission",
            "Expected": "Approved",
            "GSTIN": "29ABCDE1234F1Z5",
            "PAN": "ABCDE1234F",
            "Bank name": "Aster Components Pvt Ltd",
            "Vendor": "Aster Components Pvt Ltd",
            "Note": (
                "All required fields present; formats valid; "
                "names consistent."
            ),
        },

        {
            "Scenario": "Missing documentation details",
            "Expected": "Pending",
            "GSTIN": "",
            "PAN": "FGHIJ5678K",
            "Bank name": "Bluepeak Logistics",
            "Vendor": "Bluepeak Logistics",
            "Note": (
                "GSTIN missing; system requests clarification."
            ),
        },

        {
            "Scenario": "Invalid PAN format",
            "Expected": "Rejected",
            "GSTIN": "27ABCDE1234F1Z5",
            "PAN": "12345",
            "Bank name": "Crestline Tools",
            "Vendor": "Crestline Tools",
            "Note": (
                "PAN format fails configured validation."
            ),
        },

        {
            "Scenario": "Bank name mismatch",
            "Expected": "Pending",
            "GSTIN": "29LMNOP1234Q1Z2",
            "PAN": "LMNOP1234Q",
            "Bank name": "Different Person",
            "Vendor": "Delta Industrial Supplies",
            "Note": (
                "Potential account-holder mismatch is routed "
                "for manual review."
            ),
        },

    ]

    st.dataframe(
        pd.DataFrame(scenarios),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "To test these, copy the field values into the New submission tab. "
        "Reusing a GSTIN/document will also trigger duplicate checks."
    )


# -------------------- Footer --------------------

st.divider()

st.caption(
    "Prototype limitations: GSTIN/PAN checks validate format only; "
    "there is no live government or bank verification. Decisions are "
    "configurable screening outcomes, not legal or compliance determinations."
)
