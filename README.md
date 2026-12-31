# Vendor Onboarding Automation

An AI-assisted vendor onboarding prototype built using Streamlit and Python. The application streamlines the initial vendor registration process through document text extraction, structured data capture, automated validation, explainable decisions, human review, and audit logging.

## Problem Statement

Traditional vendor onboarding often involves manually reviewing multiple documents, checking vendor information, identifying missing details, and coordinating follow-ups. This can lead to delays, inconsistent validation, and limited visibility into the approval process.

This application demonstrates a structured workflow that helps procurement and operations teams screen vendor submissions and identify cases requiring further attention.

## Key Features

- **Vendor registration:** Capture legal company name, country, GSTIN, PAN, bank account details, bank account holder name, and contact email.
- **PDF document processing:** Upload multiple PDF documents and extract selectable text using PyPDF.
- **Optional AI-assisted extraction:** Use the OpenAI API to extract structured vendor information from document text when an API key is configured.
- **Automated validation:** Check mandatory fields, GSTIN and PAN formats, email format, bank account character validity, duplicate documents, duplicate GSTINs, repeated bank accounts, and vendor/bank-holder name consistency.
- **Explainable decisions:** Classify submissions as Approved, Pending, or Rejected, with Low, Medium, or High risk levels.
- **Vendor communication:** Generate a follow-up message based on the validation outcome.
- **Human review:** Allow reviewers to approve or reject Pending submissions with a reviewer name and justification.
- **Audit trail:** Record validation events and manual review decisions.
- **Operations dashboard:** View submission records, decision distribution, validation results, and follow-up messages.
- **Demo scenarios:** Run four synthetic cases to demonstrate different onboarding outcomes.

## Workflow

1. Vendor uploads supporting PDF documents or enters details manually.
2. The application extracts selectable PDF text. AI-assisted extraction is optional.
3. Extracted details are presented for user verification and correction.
4. The validation engine runs configured checks.
5. The system assigns an outcome:
   - **Approved:** No configured warnings or hard failures.
   - **Pending:** One or more warnings require clarification or manual verification.
   - **Rejected:** One or more hard validation failures are detected.
6. A follow-up communication is generated.
7. Pending submissions can be reviewed by a human reviewer.
8. Submission events and reviewer decisions are stored in the audit trail.

## Decision Logic

| Condition | Outcome | Risk |
|---|---|---|
| No warnings or hard failures | Approved | Low |
| One or more warnings, no hard failures | Pending | Medium |
| One or more hard failures | Rejected | High |

Examples of configured checks:

- Missing mandatory information generates a warning.
- Invalid GSTIN or PAN format generates a hard failure.
- Invalid email format generates a warning.
- Non-numeric bank account information generates a warning.
- Duplicate documents and duplicate GSTINs generate hard failures.
- A repeated bank account generates a warning.
- A low similarity between the vendor legal name and bank account holder name generates a warning.

## Demonstration Scenarios

The application includes four synthetic test cases:

| Scenario | Example vendor | Expected outcome |
|---|---|---|
| Valid vendor information | Aster Components Pvt Ltd | Approved |
| Missing information | Bluepeak Logistics | Pending |
| Bank account holder mismatch | Delta Industrial Supplies | Pending |
| Invalid tax identifiers | Crestline Tools | Rejected |

These scenarios demonstrate how the decision engine handles complete submissions, incomplete information, potential ownership mismatches, and invalid tax formats.

## Technology Stack

- Python
- Streamlit
- Pandas
- SQLite
- PyPDF
- OpenAI API (optional)

## Run Locally

Clone the repository:

```bash
git clone <your-github-repository-url>
cd <repository-folder>
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Run the application:

```bash
streamlit run app.py
```

For optional AI-assisted extraction, configure an OpenAI API key through an environment variable or Streamlit secrets. The application can also run using its text extraction and manual-entry fallback.

## Limitations and Future Improvements

This is a prototype intended to demonstrate the vendor onboarding workflow.

- GSTIN and PAN checks validate format only; they do not verify records against live government databases.
- Bank account validation is limited to basic character checks and name-consistency screening. No live bank verification is performed.
- Scanned PDFs are not processed using OCR; manual entry is required when selectable text is unavailable.
- Document categories are selected by the user rather than automatically classified.
- Human review is available for Pending submissions and supports an Approve or Reject decision.
- SQLite is used for prototype storage. A production deployment should use persistent managed database storage, authentication, access controls, and secure document storage.

## Deployment

The application can be deployed using Streamlit Community Cloud by connecting the GitHub repository and selecting `app.py` as the application entry point.

---

**Project:** Vendor Onboarding Automation  
**Purpose:** Demonstration of an explainable, AI-assisted vendor onboarding workflow for procurement and operations.
