
import os
import re
import io
import json
import sqlite3
import hashlib
from datetime import datetime
from difflib import SequenceMatcher

import pandas as pd
import streamlit as st
from pypdf import PdfReader


DB_PATH = os.getenv("VENDOR_DB_PATH", "vendor_onboarding.db")


st.set_page_config(
    page_title="Vendor Onboarding | AI Ops",
    page_icon="🧾",
    layout="wide"
)


# ============================================================
# 1. DATABASE
# ============================================================

def db():
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row

    conn.execute("""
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
    """)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            vendor_id INTEGER,
            timestamp TEXT,
            event TEXT,
            detail TEXT
        )
    """)

    conn.commit()
    return conn


def log_event(conn, vendor_id, event, detail):
    conn.execute(
        """
        INSERT INTO audit
        (vendor_id, timestamp, event, detail)
        VALUES (?, ?, ?, ?)
        """,
        (
            vendor_id,
            datetime.now().isoformat(timespec="seconds"),
            event,
            detail
        )
    )
    conn.commit()


# ============================================================
# 2. DOCUMENT EXTRACTION
# ============================================================

def extract_pdf_text(file_bytes):
    try:
        reader = PdfReader(io.BytesIO(file_bytes))

        return "\n".join(
            page.extract_text() or ""
            for page in reader.pages
        )

    except Exception:
        return ""


def extract_fields(document_text):

    keys = [
        "vendor_name",
        "country",
        "gstin",
        "pan",
        "bank_account",
        "bank_name",
        "email"
    ]

    api_key = os.getenv("OPENAI_API_KEY")

    if api_key and document_text.strip():

        try:
            from openai import OpenAI

            client = OpenAI(api_key=api_key)

            prompt = (
                "Extract vendor onboarding information from "
                "the document text. Return only valid JSON with "
                "these keys: vendor_name, country, gstin, pan, "
                "bank_account, bank_name, email. "
                "Use empty strings for unavailable fields. "
                "Do not guess missing information.\n\n"
                + document_text[:16000]
            )

            response = client.responses.create(
                model=os.getenv(
                    "OPENAI_MODEL",
                    "gpt-4.1-mini"
                ),
                input=prompt
            )

            raw = response.output_text.strip()

            raw = re.sub(
                r"^```(?:json)?|```$",
                "",
                raw,
                flags=re.MULTILINE
            ).strip()

            result = json.loads(raw)

            return {
                key: str(result.get(key, "") or "")
                for key in keys
            }, "AI-assisted extraction"

        except Exception as exc:
            st.warning(
                "AI extraction unavailable. "
                f"Using text/manual verification instead. ({exc})"
            )

    patterns = {
        "vendor_name": (
            r"(?:legal\s+)?(?:vendor|company)\s+name"
        ),
        "country": r"country",
        "gstin": r"gstin|gst\s*in",
        "pan": r"\bpan\b",
        "bank_account": r"account\s+(?:number|no\.?)",
        "bank_name": (
            r"(?:bank\s+account\s+holder\s+name|"
            r"account\s+holder\s+name|bank\s+name)"
        ),
        "email": r"email(?:\s+address)?"
    }

    result = {key: "" for key in keys}

    for key, label in patterns.items():

        match = re.search(
            r"(?im)^\s*(?:" + label + r")\s*[:\-]\s*(.+?)\s*$",
            document_text
        )

        if match:
            result[key] = match.group(1).strip()

    return result, "PDF text extraction / manual verification"


# ============================================================
# 3. VALIDATION ENGINE
# ============================================================

def clean(value):
    return re.sub(
        r"\s+",
        " ",
        str(value or "")
    ).strip()


def valid_gstin(value):
    value = re.sub(
        r"\s",
        "",
        clean(value).upper()
    )

    return bool(
        re.fullmatch(
            r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]",
            value
        )
    )


def valid_pan(value):
    value = re.sub(
        r"\s",
        "",
        clean(value).upper()
    )

    return bool(
        re.fullmatch(
            r"[A-Z]{5}\d{4}[A-Z]",
            value
        )
    )


def validate(data, conn, document_hash, is_demo=False):

    passed = []
    warnings = []
    hard = []

    required = [
        "vendor_name",
        "gstin",
        "pan",
        "bank_account",
        "bank_name",
        "email"
    ]

    missing = [
        field
        for field in required
        if not clean(data.get(field))
    ]

    if missing:
        warnings.append(
            "Missing required information: "
            + ", ".join(missing)
        )
    else:
        passed.append("All required fields are present")

    gstin = clean(data.get("gstin")).replace(" ", "").upper()
    pan = clean(data.get("pan")).replace(" ", "").upper()
    email = clean(data.get("email"))

    bank_account = re.sub(
        r"\s",
        "",
        clean(data.get("bank_account"))
    )

    if gstin:
        if valid_gstin(gstin):
            passed.append("GSTIN format is valid")
        else:
            hard.append("GSTIN format is invalid")

    if pan:
        if valid_pan(pan):
            passed.append("PAN format is valid")
        else:
            hard.append("PAN format is invalid")

    if gstin and pan and valid_gstin(gstin) and valid_pan(pan):

        if gstin[2:12] == pan:
            passed.append(
                "PAN and GSTIN identifiers are consistent"
            )
        else:
            hard.append(
                "PAN does not match the PAN embedded in GSTIN"
            )

    if email:
        if re.fullmatch(
            r"[^@\s]+@[^@\s]+\.[^@\s]+",
            email
        ):
            passed.append("Email format is valid")
        else:
            warnings.append(
                "Email address format needs review"
            )

    if bank_account:

        if bank_account.isdigit() and 9 <= len(bank_account) <= 18:
            passed.append(
                "Bank account number format is plausible"
            )
        else:
            warnings.append(
                "Bank account number format needs manual verification"
            )

    # Demo scenarios are fully isolated from database records.
    # Real submissions are checked against other real submissions.

    if is_demo:
        existing_rows = []

    else:
        existing_rows = conn.execute(
            """
            SELECT id, gstin, bank_account, document_hash
            FROM vendors
            WHERE COALESCE(document_name, '') != 'Synthetic demo data'
            """
        ).fetchall()

    if document_hash:

        for existing in existing_rows:

            if (
                existing["document_hash"]
                and existing["document_hash"] == document_hash
            ):
                hard.append(
                    "Duplicate document detected "
                    f"(matches submission #{existing['id']})"
                )
                break

    if gstin:

        for existing in existing_rows:

            old_gstin = clean(existing["gstin"]).upper()

            if old_gstin and gstin == old_gstin:
                hard.append(
                    "Duplicate GSTIN detected "
                    f"(matches submission #{existing['id']})"
                )
                break

    if bank_account:

        for existing in existing_rows:

            old_bank = re.sub(
                r"\s",
                "",
                clean(existing["bank_account"])
            )

            if old_bank and bank_account == old_bank:
                warnings.append(
                    "Bank account already appears in submission "
                    f"#{existing['id']}; investigate ownership"
                )
                break

    vendor_name = clean(data.get("vendor_name"))
    bank_name = clean(data.get("bank_name"))

    if vendor_name and bank_name:

        similarity = SequenceMatcher(
            None,
            vendor_name.lower(),
            bank_name.lower()
        ).ratio()

        if similarity < 0.45:
            warnings.append(
                "Vendor legal name and bank account name "
                "appear inconsistent; manual verification required"
            )
        else:
            passed.append(
                "Vendor name and bank account name "
                "are broadly consistent"
            )

    if hard:
        status = "Rejected"
        risk = "High"

    elif warnings:
        status = "Pending"
        risk = "Medium"

    else:
        status = "Approved"
        risk = "Low"

    return status, risk, passed, warnings, hard


# ============================================================
# 4. VENDOR COMMUNICATION
# ============================================================

def make_follow_up(status, warnings, hard):

    if status == "Approved":
        return (
            "Your vendor registration has passed the "
            "configured checks and is approved for the "
            "next onboarding stage."
        )

    issues = warnings + hard

    if status == "Rejected":
        return (
            "Your submission could not be approved because: "
            + "; ".join(issues)
            + ". Please contact the procurement team "
            "for clarification."
        )

    return (
        "Your vendor registration is pending review. "
        "Please provide or clarify: "
        + "; ".join(issues)
        + "."
    )


# ============================================================
# 5. APPLICATION HEADER
# ============================================================

st.title("🧾 Vendor Onboarding Automation")

st.caption(
    "AI-assisted extraction • deterministic checks • "
    "explainable decisions • human review • audit trail"
)

with st.sidebar:

    st.header("System configuration")

    st.write(
        "**AI extraction:** "
        + (
            "Enabled (API key detected)"
            if os.getenv("OPENAI_API_KEY")
            else "Optional — text/manual fallback active"
        )
    )

    st.write("**Storage:** SQLite database")

    st.info(
        "Prototype limitation: GSTIN/PAN checks validate "
        "format only. No live government, bank, sanctions, "
        "or registry verification is performed."
    )


tab1, tab2, tab3 = st.tabs(
    [
        "➕ New submission",
        "📊 Operations dashboard",
        "🧪 Demo scenarios"
    ]
)


# ============================================================
# 6. TAB 1 — NEW SUBMISSION
# ============================================================

with tab1:

    st.subheader("1. Upload vendor documents")

    uploaded_files = st.file_uploader(
        "Upload vendor documents (multiple PDFs supported)",
        type=["pdf"],
        accept_multiple_files=True,
        help=(
            "Upload company registration, GST certificate, "
            "PAN card and cancelled cheque / bank proof."
        ),
        key="vendor_documents"
    )

    combined_text_parts = []
    document_hashes = []
    uploaded_names = []
    document_summary = []

    if uploaded_files:

        st.markdown("### Uploaded document checklist")

        for index, uploaded_file in enumerate(uploaded_files):

            st.markdown(
                f"**Document {index + 1}: {uploaded_file.name}**"
            )

            document_type = st.selectbox(
                f"Document category — {uploaded_file.name}",
                [
                    "Company registration certificate",
                    "GST registration certificate",
                    "PAN card",
                    "Cancelled cheque / bank proof",
                    "Other supporting document"
                ],
                key=f"doctype_{index}_{uploaded_file.name}"
            )

            file_bytes = uploaded_file.getvalue()

            file_hash = hashlib.sha256(
                file_bytes
            ).hexdigest()

            document_hashes.append(file_hash)
            uploaded_names.append(uploaded_file.name)

            file_text = extract_pdf_text(file_bytes)

            document_summary.append({
                "File name": uploaded_file.name,
                "Document type": document_type,
                "Extraction": (
                    "Text extracted"
                    if file_text.strip()
                    else "No selectable text — manual review needed"
                ),
                "Characters": len(file_text)
            })

            if file_text.strip():

                combined_text_parts.append(
                    f"\nDOCUMENT TYPE: {document_type}\n"
                    f"FILE NAME: {uploaded_file.name}\n"
                    f"{file_text}"
                )

                st.success(
                    f"{document_type}: text extracted successfully."
                )

            else:

                st.warning(
                    f"{uploaded_file.name}: no selectable text found. "
                    "Enter details manually; scanned-PDF OCR is "
                    "not enabled in this prototype."
                )

        st.dataframe(
            pd.DataFrame(document_summary),
            use_container_width=True,
            hide_index=True
        )

        with st.expander("Document text preview"):

            st.text(
                "\n\n".join(combined_text_parts)[:10000]
                or "No selectable text found in uploaded PDFs."
            )

    else:

        st.info(
            "Upload one or more vendor supporting PDFs, "
            "or enter the details manually below."
        )

    combined_text = "\n".join(combined_text_parts)

    document_hash = ""

    if document_hashes:
        document_hash = hashlib.sha256(
            "|".join(sorted(document_hashes)).encode("utf-8")
        ).hexdigest()

    initial, extraction_method = extract_fields(combined_text)

    st.caption(
        f"Extraction route: {extraction_method}. "
        "Review and correct every field before processing."
    )

    with st.form("vendor_submission_form", clear_on_submit=False):

        left, right = st.columns(2)

        with left:

            vendor_name = st.text_input(
                "Legal vendor / company name",
                value=initial.get("vendor_name", "")
            )

            country = st.text_input(
                "Country",
                value=initial.get("country", "India")
            )

            gstin = st.text_input(
                "GSTIN",
                value=initial.get("gstin", "")
            )

            pan = st.text_input(
                "PAN",
                value=initial.get("pan", "")
            )

        with right:

            bank_name = st.text_input(
                "Bank account holder name",
                value=initial.get("bank_name", "")
            )

            bank_account = st.text_input(
                "Bank account number",
                value=initial.get("bank_account", "")
            )

            email = st.text_input(
                "Vendor contact email",
                value=initial.get("email", "")
            )

        submitted = st.form_submit_button(
            "Run onboarding checks",
            type="primary"
        )

    if submitted:

        if not vendor_name.strip():

            st.error(
                "Vendor legal name is required to create a submission."
            )

        else:

            conn = db()

            data = {
                "vendor_name": vendor_name.strip(),
                "country": country.strip(),
                "gstin": gstin.strip().upper(),
                "pan": pan.strip().upper(),
                "bank_name": bank_name.strip(),
                "bank_account": bank_account.strip(),
                "email": email.strip()
            }

            status, risk, passed, warnings, hard = validate(
                data,
                conn,
                document_hash,
                is_demo=False
            )

            follow_up = make_follow_up(
                status,
                warnings,
                hard
            )

            cursor = conn.execute(
                """
                INSERT INTO vendors (
                    created_at, vendor_name, country, gstin, pan,
                    bank_account, bank_name, email, document_name,
                    document_hash, extracted_json, status, risk_level,
                    reasons, follow_up
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    datetime.now().isoformat(timespec="seconds"),
                    data["vendor_name"],
                    data["country"],
                    data["gstin"],
                    data["pan"],
                    data["bank_account"],
                    data["bank_name"],
                    data["email"],
                    ", ".join(uploaded_names),
                    document_hash,
                    json.dumps(data),
                    status,
                    risk,
                    json.dumps({
                        "passed": passed,
                        "warnings": warnings,
                        "hard": hard
                    }),
                    follow_up
                )
            )

            vendor_id = cursor.lastrowid
            conn.commit()

            log_event(
                conn,
                vendor_id,
                "VALIDATION_COMPLETED",
                f"Status={status}; Risk={risk}"
            )

            conn.close()

            st.session_state["last_result"] = {
                "id": vendor_id,
                "status": status,
                "risk": risk,
                "passed": passed,
                "warnings": warnings,
                "hard": hard,
                "follow": follow_up
            }

            st.success(
                f"Submission #{vendor_id} processed successfully."
            )

    if "last_result" in st.session_state:

        result = st.session_state["last_result"]

        st.divider()

        st.subheader(
            f"Decision for submission #{result['id']}"
        )

        status_color = {
            "Approved": "green",
            "Pending": "orange",
            "Rejected": "red"
        }[result["status"]]

        st.markdown(
            f"### :{status_color}[{result['status']}] "
            f"· {result['risk']} risk"
        )

        c1, c2, c3 = st.columns(3)

        c1.metric("Checks passed", len(result["passed"]))
        c2.metric("Warnings", len(result["warnings"]))
        c3.metric("Hard failures", len(result["hard"]))

        sections = [
            ("Passed checks", result["passed"]),
            ("Warnings", result["warnings"]),
            ("Hard failures", result["hard"])
        ]

        for heading, items in sections:

            if items:

                st.markdown(f"**{heading}**")

                for item in items:
                    st.write("• " + item)

        st.markdown("**Vendor communication draft**")
        st.info(result["follow"])

        st.caption(
            "Automated outcomes are screening recommendations. "
            "A human reviewer should verify high-impact findings "
            "before onboarding."
        )


# ============================================================
# 7. TAB 2 — OPERATIONS DASHBOARD
# ============================================================

with tab2:

    st.subheader("Onboarding overview")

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
            email,
            document_name
        FROM vendors
        ORDER BY id DESC
        """,
        conn
    )

    if df.empty:

        st.info(
            "No submissions yet. Add a vendor or load the demo scenarios."
        )

    else:

        # Identify demo records without changing stored data.
        df["record_type"] = df["document_name"].apply(
            lambda value: (
                "Demo"
                if str(value or "") == "Synthetic demo data"
                else "Real"
            )
        )

        st.markdown("### Submission overview")

        total_real = int((df["record_type"] == "Real").sum())
        total_demo = int((df["record_type"] == "Demo").sum())

        m1, m2, m3 = st.columns(3)

        m1.metric("All submissions", len(df))
        m2.metric("Real submissions", total_real)
        m3.metric("Demo submissions", total_demo)

        st.divider()

        filter_choice = st.radio(
            "View submissions",
            [
                "All submissions",
                "Real submissions",
                "Demo submissions"
            ],
            horizontal=True,
            key="submission_type_filter"
        )

        if filter_choice == "Real submissions":
            view_df = df[df["record_type"] == "Real"].copy()

        elif filter_choice == "Demo submissions":
            view_df = df[df["record_type"] == "Demo"].copy()

        else:
            view_df = df.copy()

        # Status metrics for the selected view.
        c1, c2, c3, c4 = st.columns(4)

        c1.metric("Displayed submissions", len(view_df))

        c2.metric(
            "Approved",
            int((view_df["status"] == "Approved").sum())
        )

        c3.metric(
            "Pending",
            int((view_df["status"] == "Pending").sum())
        )

        c4.metric(
            "Rejected",
            int((view_df["status"] == "Rejected").sum())
        )

        # Decision distribution.
        st.markdown("### Decision distribution")

        status_order = [
            "Approved",
            "Pending",
            "Rejected"
        ]

        status_counts = (
            view_df["status"]
            .value_counts()
            .reindex(status_order, fill_value=0)
        )

        chart_df = pd.DataFrame({
            "Submissions": status_counts
        })

        st.bar_chart(chart_df)

        # Pending review queue.
        st.markdown("### Pending review queue")

        pending_df = view_df[
            view_df["status"] == "Pending"
        ]

        if pending_df.empty:

            st.success(
                "There are no pending submissions in the selected view."
            )

        else:

            st.warning(
                f"{len(pending_df)} submission(s) require manual review."
            )

            st.dataframe(
                pending_df[
                    [
                        "id",
                        "vendor_name",
                        "country",
                        "gstin",
                        "risk_level",
                        "created_at",
                        "record_type"
                    ]
                ],
                use_container_width=True,
                hide_index=True
            )

        # Submission register.
        st.markdown("### Submission register")

        display_df = view_df[
            [
                "id",
                "created_at",
                "vendor_name",
                "country",
                "record_type",
                "status",
                "risk_level",
                "gstin",
                "email"
            ]
        ].rename(
            columns={"record_type": "Type"}
        )

        st.dataframe(
            display_df,
            use_container_width=True,
            hide_index=True
        )

        # Inspect records within the selected filter.
        st.markdown("### Submission details and review")

        if view_df.empty:

            st.info(
                "No records are available under this filter."
            )

        else:

            selected_id = st.selectbox(
                "Inspect submission",
                view_df["id"].tolist(),
                format_func=lambda value: (
                    f"#{value} — "
                    f"{view_df.loc[view_df['id'] == value, 'vendor_name'].iloc[0]}"
                ),
                key="inspect_vendor"
            )

            row = conn.execute(
                "SELECT * FROM vendors WHERE id = ?",
                (int(selected_id),)
            ).fetchone()

            if row:

                st.markdown(
                    f"**Vendor:** {row['vendor_name']} "
                    f"· **Decision:** {row['status']}"
                )

                try:
                    reasons = json.loads(row["reasons"] or "{}")
                except json.JSONDecodeError:
                    reasons = {}

                st.markdown("**Validation results**")
                st.json(reasons)

                st.markdown("**Follow-up draft**")
                st.write(row["follow_up"])

                # Human review.
                st.divider()

                st.markdown("### Human review")

                review_data = reasons.get("human_review")

                if review_data:

                    st.success(
                        f"This submission has already been marked "
                        f"{review_data.get('decision')}."
                    )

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
                        f"Reviewed at: {review_data.get('reviewed_at', '')}"
                    )

                elif row["status"] == "Pending":

                    st.warning(
                        "This vendor requires manual verification "
                        "before onboarding can be completed."
                    )

                    with st.form(f"review_form_{selected_id}"):

                        reviewer_decision = st.radio(
                            "Final reviewer decision",
                            ["Approve", "Reject"],
                            horizontal=True
                        )

                        reviewer_name = st.text_input(
                            "Reviewer name",
                            placeholder="e.g. Procurement Reviewer"
                        )

                        reviewer_remarks = st.text_area(
                            "Review remarks / justification",
                            placeholder=(
                                "Explain the evidence checked and "
                                "why the decision is appropriate."
                            )
                        )

                        review_submitted = st.form_submit_button(
                            "Submit review decision",
                            type="primary"
                        )

                    if review_submitted:

                        if (
                            not reviewer_name.strip()
                            or not reviewer_remarks.strip()
                        ):

                            st.error(
                                "Enter both reviewer name and review remarks."
                            )

                        else:

                            final_status = (
                                "Approved"
                                if reviewer_decision == "Approve"
                                else "Rejected"
                            )

                            final_risk = (
                                "Reviewed"
                                if final_status == "Approved"
                                else "High"
                            )

                            reasons["human_review"] = {
                                "reviewer": reviewer_name.strip(),
                                "decision": final_status,
                                "remarks": reviewer_remarks.strip(),
                                "reviewed_at": datetime.now().isoformat(
                                    timespec="seconds"
                                )
                            }

                            if final_status == "Approved":

                                new_follow_up = (
                                    "Your vendor registration has been "
                                    "approved following manual review. "
                                    "The onboarding process may proceed "
                                    "to the next stage."
                                )

                            else:

                                new_follow_up = (
                                    "Your vendor registration has been "
                                    "rejected following manual review. "
                                    "Reason: "
                                    + reviewer_remarks.strip()
                                )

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
                                    final_status,
                                    final_risk,
                                    json.dumps(reasons),
                                    new_follow_up,
                                    int(selected_id)
                                )
                            )

                            conn.commit()

                            log_event(
                                conn,
                                int(selected_id),
                                "HUMAN_REVIEW_DECISION",
                                (
                                    f"Reviewer={reviewer_name.strip()}; "
                                    f"Decision={final_status}; "
                                    f"Remarks={reviewer_remarks.strip()}"
                                )
                            )

                            st.success(
                                f"Submission #{selected_id} updated to "
                                f"{final_status}."
                            )

                            st.rerun()

                else:

                    st.info(
                        "No manual review is currently required "
                        "for this submission."
                    )

                # Audit trail.
                st.markdown("### Audit trail")

                audit_df = pd.read_sql_query(
                    """
                    SELECT timestamp, event, detail
                    FROM audit
                    WHERE vendor_id = ?
                    ORDER BY id
                    """,
                    conn,
                    params=(int(selected_id),)
                )

                if audit_df.empty:

                    st.caption("No audit events recorded.")

                else:

                    st.dataframe(
                        audit_df,
                        use_container_width=True,
                        hide_index=True
                    )

    conn.close()


# ============================================================
# 8. TAB 3 — DEMO SCENARIOS
# ============================================================

with tab3:

    st.subheader("Run realistic test scenarios")

    st.write(
        "Create sample vendor records to demonstrate the "
        "decision engine. These are synthetic test records, "
        "not real companies. Demo records are isolated from "
        "real vendor duplicate checks."
    )

    scenarios = {

        "Valid vendor — expected Approved": {
            "vendor_name": "Aster Components Pvt Ltd",
            "country": "India",
            "gstin": "29ABCDE1234F1Z5",
            "pan": "ABCDE1234F",
            "bank_name": "Aster Components Pvt Ltd",
            "bank_account": "123456789012",
            "email": "accounts@astercomponents.example"
        },

        "Missing information — expected Pending": {
            "vendor_name": "Bluepeak Logistics",
            "country": "India",
            "gstin": "",
            "pan": "",
            "bank_name": "Bluepeak Logistics",
            "bank_account": "",
            "email": "vendor@bluepeak.example"
        },

        "Bank holder mismatch — expected Pending": {
            "vendor_name": "Delta Industrial Supplies",
            "country": "India",
            "gstin": "29LMNOP1234Q1Z2",
            "pan": "LMNOP1234Q",
            "bank_name": "R K Enterprises",
            "bank_account": "987654321098",
            "email": "onboarding@deltaindustrial.example"
        },

        "Invalid tax identifiers — expected Rejected": {
            "vendor_name": "Crestline Tools",
            "country": "India",
            "gstin": "QWERTYUIOP123",
            "pan": "123INVALID",
            "bank_name": "Crestline Tools",
            "bank_account": "112233445566",
            "email": "crestline@example.com"
        }
    }

    chosen_scenario = st.selectbox(
        "Choose a scenario",
        list(scenarios.keys())
    )

    st.json(scenarios[chosen_scenario])

    if st.button(
        "Run selected demo scenario",
        type="primary",
        key="run_demo_scenario"
    ):

        conn = db()

        data = scenarios[chosen_scenario]

        status, risk, passed, warnings, hard = validate(
            data,
            conn,
            "",
            is_demo=True
        )

        follow_up = make_follow_up(
            status,
            warnings,
            hard
        )

        reasons = {
            "passed": passed,
            "warnings": warnings,
            "hard": hard,
            "record_type": "Synthetic demo"
        }

        cursor = conn.execute(
            """
            INSERT INTO vendors (
                created_at, vendor_name, country, gstin, pan,
                bank_account, bank_name, email, document_name,
                document_hash, extracted_json, status, risk_level,
                reasons, follow_up
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                datetime.now().isoformat(timespec="seconds"),
                data["vendor_name"],
                data["country"],
                data["gstin"],
                data["pan"],
                data["bank_account"],
                data["bank_name"],
                data["email"],
                "Synthetic demo data",
                "",
                json.dumps(data),
                status,
                risk,
                json.dumps(reasons),
                follow_up
            )
        )

        demo_id = cursor.lastrowid
        conn.commit()

        log_event(
            conn,
            demo_id,
            "DEMO_SCENARIO_RUN",
            (
                f"Scenario={chosen_scenario}; "
                f"Status={status}; Risk={risk}"
            )
        )

        conn.close()

        st.session_state["last_demo_id"] = demo_id

        st.success(
            f"Demo scenario created as submission #{demo_id}: "
            f"{status} ({risk} risk). "
            "Open the Operations dashboard to inspect it."
        )


# ============================================================
# 9. FOOTER
# ============================================================

st.caption(
    "Prototype note: format validation and document text "
    "extraction are not equivalent to official verification. "
    "OCR for scanned PDFs and live external checks are not "
    "included unless separately integrated."
)
