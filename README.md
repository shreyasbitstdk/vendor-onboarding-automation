# Vendor Onboarding Automation — PS-2

A local Streamlit prototype for the AI Solutions Associate case study.

## Run locally
1. Install Python 3.10 or newer.
2. Unzip this folder.
3. Open a terminal in this folder and run:
   ```bash
   python -m venv .venv
   # Windows:
   .venv\Scripts\activate
   # macOS/Linux:
   source .venv/bin/activate
   pip install -r requirements.txt
   streamlit run app.py
   ```
4. Open the local URL printed by Streamlit.

## Optional AI extraction
Set an OpenAI API key as an environment variable before launching:
- Windows PowerShell: `$env:OPENAI_API_KEY="your-key"`
- macOS/Linux: `export OPENAI_API_KEY="your-key"`

The app then attempts structured extraction from selectable PDF text. Without a key, it uses conservative labelled-text extraction and manual review. Do not commit API keys to source control.

## Current workflow
PDF upload -> text extraction -> human review/edit -> deterministic screening rules -> Approved/Pending/Rejected -> dashboard + audit log + follow-up draft.

## Test cases
Use the Demo scenarios tab:
- Clean submission: expected Approved
- Missing GSTIN: expected Pending
- Invalid PAN format: expected Rejected
- Bank account holder name mismatch: expected Pending

Use unique GSTINs and documents when testing because duplicate detection is enabled.

## Important limitations
- GSTIN and PAN checks are format checks only, not live registration verification.
- No live bank-account ownership, sanctions, tax-authority, or government database checks.
- Scanned PDFs need OCR or manual field entry; OCR is not included in this starter build.
- Name similarity is a review signal, not a fraud conclusion.
- The system is a demonstration prototype, not a production compliance system.
- Human review is required before any real vendor approval or rejection.

## Suggested next enhancements
1. Add OCR for scanned PDFs.
2. Add a reviewer queue with approve/request-information/reject actions.
3. Add configurable country-specific validation rules.
4. Add email integration for sending follow-up drafts after human approval.
5. Add role-based access, encryption, retention controls, and stronger audit integrity before production use.
