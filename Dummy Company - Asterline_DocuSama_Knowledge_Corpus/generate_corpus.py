from __future__ import annotations

import csv
import io
import re
import textwrap
from collections import Counter
from pathlib import Path

import pymupdf as fitz
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.dml.color import RGBColor as PptxRGB
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches as PptxInches, Pt as PptxPt


ROOT = Path(__file__).resolve().parent
COMPANY = "Asterline Systems, Inc."
PRODUCT = "DocuSama"
ISSUED = "2026-03-01"
PAGE_COUNT = 30

AREA_LABELS = {
    "01_Global_Policies": "Company-wide policy and governance coverage",
    "02_Finance": "Finance department coverage",
    "03_Engineering_DocuSama": "Software engineering and DocuSama coverage",
    "04_Support_Admin_Ops": "Customer support, administration, and operations coverage",
    "05_Miscellaneous": "Other company functions and reference material",
}

CATEGORY_BY_CODE = {
    "POL-01": "Governance_Risk_and_Ethics",
    "POL-02": "Security_Privacy_and_Trust",
    "POL-03": "Security_Privacy_and_Trust",
    "POL-04": "Legal_Records_and_Contracting",
    "POL-05": "People_and_Workplace",
    "POL-06": "Governance_Risk_and_Ethics",
    "POL-07": "Supplier_Risk_and_Procurement",
    "POL-08": "People_and_Workplace",
    "POL-09": "Business_Continuity_and_Incident_Response",
    "POL-10": "Governance_Risk_and_Ethics",
    "FIN-01": "Finance_Accounting_and_Close",
    "FIN-02": "Finance_Accounting_and_Close",
    "FIN-03": "Financial_Planning_and_Treasury",
    "FIN-04": "Financial_Planning_and_Treasury",
    "FIN-05": "Procure_to_Pay_and_Expense",
    "FIN-06": "Revenue_Tax_and_Payroll",
    "FIN-07": "Revenue_Tax_and_Payroll",
    "FIN-08": "Revenue_Tax_and_Payroll",
    "FIN-09": "Procure_to_Pay_and_Expense",
    "FIN-10": "Finance_Accounting_and_Close",
    "ENG-01": "Product_and_Platform_Engineering",
    "ENG-02": "Product_and_Platform_Engineering",
    "ENG-03": "Product_and_Platform_Engineering",
    "ENG-04": "Security_Privacy_and_Trust",
    "ENG-05": "Document_Intelligence_and_AI",
    "ENG-06": "Product_and_Platform_Engineering",
    "ENG-07": "Product_and_Platform_Engineering",
    "ENG-08": "Product_and_Platform_Engineering",
    "ENG-09": "Document_Intelligence_and_AI",
    "ENG-10": "Document_Intelligence_and_AI",
    "OPS-01": "Customer_Support_and_Success",
    "OPS-02": "Customer_Implementation_and_Commercial",
    "OPS-03": "Customer_Support_and_Success",
    "OPS-04": "Business_Continuity_and_Incident_Response",
    "OPS-05": "IT_Service_and_Asset_Management",
    "OPS-06": "People_and_Workplace",
    "OPS-07": "Business_Continuity_and_Incident_Response",
    "OPS-08": "Security_Privacy_and_Trust",
    "OPS-09": "IT_Service_and_Asset_Management",
    "OPS-10": "Customer_Support_and_Success",
    "MISC-01": "Customer_Implementation_and_Commercial",
    "MISC-02": "Product_and_Platform_Engineering",
    "MISC-03": "Customer_Implementation_and_Commercial",
    "MISC-04": "Legal_Records_and_Contracting",
    "MISC-05": "Product_Strategy_and_Market_Operations",
    "MISC-06": "Product_Strategy_and_Market_Operations",
    "MISC-07": "Data_Governance_and_Knowledge",
    "MISC-08": "Customer_Implementation_and_Commercial",
    "MISC-09": "Governance_Risk_and_Ethics",
    "MISC-10": "Data_Governance_and_Knowledge",
}


def D(
    area: str,
    code: str,
    title: str,
    owner: str,
    purpose: str,
    rule: str,
    steps: tuple[str, ...],
    case: str,
    control: str,
    system: str,
    evidence: str,
    threshold: str,
    exception: str,
    metric: str,
    refs: str,
    source: str = "PDF",
    scan: tuple[int, ...] = (),
    diagram: bool = False,
) -> dict:
    return {
        "area": area,
        "category": CATEGORY_BY_CODE[code],
        "code": code,
        "title": title,
        "owner": owner,
        "purpose": purpose,
        "rule": rule,
        "steps": steps,
        "case": case,
        "control": control,
        "system": system,
        "evidence": evidence,
        "threshold": threshold,
        "exception": exception,
        "metric": metric,
        "refs": refs,
        "source": source,
        "scan": scan,
        "diagram": diagram,
    }


DOCS = [
    # 10 global company policies
    D("01_Global_Policies", "POL-01", "Code of Conduct and Workplace Ethics",
      "Chief People Officer", "Set conduct expectations for employees, officers, contractors, and board observers.",
      "Employees disclose conflicts before influencing a decision, protect confidential information, and treat colleagues and customers with respect.",
      ("Disclose the relationship or interest in the ethics register.", "Pause the affected decision and notify the independent approver.", "Document the decision, safeguards, and review date.", "Report retaliation or repeat concerns to the Board Audit Committee."),
      "A product lead's sibling bids to provide OCR services; the lead discloses the relationship and leaves vendor scoring before procurement begins.",
      "People Operations reviews open conflict declarations quarterly; the decision owner cannot approve their own exception.",
      "Ethics register; HR case system; board committee minutes", "declaration, reviewer, mitigation, and next review date",
      "Conflict declarations are due before a decision; annual ethics attestation closes on January 31.",
      "If a concern names the normal reporting manager, route it directly to the People executive or independent Board committee contact.",
      "100% annual attestation completion; conflicts mitigated before decision", "POL-06; POL-10; FIN-05", "DOCX"),
    D("01_Global_Policies", "POL-02", "Information Security and Acceptable Use",
      "Chief Information Security Officer", "Define safe use of company identities, endpoints, networks, source code, and customer data.",
      "Company-managed identities use phishing-resistant MFA where supported; customer Restricted data is never copied to personal storage or unapproved AI services.",
      ("Authenticate through the company identity provider and least-privilege role.", "Use managed endpoints with disk encryption and current endpoint protection.", "Store work in approved repositories and classify exports before sharing.", "Report suspected credential exposure immediately and preserve evidence."),
      "An engineer receives a prompt to paste a production document into a public model; the request is declined and the approved sandbox is used with synthetic data.",
      "Security reviews privileged access monthly and all access quarterly; emergency access is time-bound and independently reviewed.",
      "Identity provider; endpoint management; source-control audit log; security case queue", "MFA status, role grant, endpoint compliance, access-review attestation",
      "Critical credentials are revoked within 30 minutes of confirmed exposure; privileged sessions expire after 60 minutes of inactivity.",
      "A suspected compromised identity is disabled first; preserve logs and notify Security before resetting or reimaging the endpoint.",
      "Quarterly access reviews completed by day 10; 100% managed-device encryption", "POL-03; POL-04; ENG-06", "DOCX", (12, 13), True),
    D("01_Global_Policies", "POL-03", "Privacy, Data Classification, and Personal Data Handling",
      "Privacy Officer", "Give teams a consistent method to identify personal information and apply purpose-limited handling.",
      "Collect only data required for a documented business purpose; customer content remains Restricted and is never repurposed for model training without written authorization.",
      ("Record purpose, data subjects, and systems in the processing inventory.", "Limit collection and access to the approved use case.", "Apply retention and deletion rules at the source and derived-copy layers.", "Route rights requests and suspected breaches to Privacy for coordinated response."),
      "A support analyst needs a customer sample to reproduce a parsing issue; the analyst uses a tenant-approved, redacted sample and records the ticket linkage.",
      "Privacy approves new high-risk processing before launch and reviews the inventory semi-annually with system owners.",
      "Processing inventory; privacy request queue; approved data-flow diagrams", "purpose, data category, system, retention, access owner, deletion evidence",
      "Privacy acknowledges a verified rights request within two business days; target closure is 30 calendar days unless law requires less.",
      "Do not infer consent from account activity. Pause secondary use when purpose or authorization is unclear.",
      "100% high-risk systems have a current processing entry; deletion jobs reconcile weekly", "POL-02; POL-04; ENG-08", "DOCX"),
    D("01_Global_Policies", "POL-04", "Records Retention, Legal Hold, and Defensible Deletion",
      "General Counsel", "Preserve business records for approved periods while removing copies that have reached end of life.",
      "A legal hold overrides ordinary deletion schedules; system owners must suspend purge jobs for identified custodians, repositories, and date ranges.",
      ("Classify the record and identify its system of record.", "Apply the approved retention schedule and record the disposition date.", "On hold notice, acknowledge custody and suspend applicable deletion.", "Release only on written Legal notice, then resume the normal schedule."),
      "Legal issues a hold covering a customer dispute; Finance preserves billing exports and Support preserves linked ticket messages while unrelated routine logs age out.",
      "Records owners reconcile active holds monthly; Legal tests a sample of hold acknowledgements twice a year.",
      "Records catalog; legal hold register; object-store lifecycle report", "record class, custodian, hold scope, preserved location, release authority",
      "Hold acknowledgement is due within one business day; deletion manifests are retained for seven years.",
      "Never delete a record to satisfy a routine request while a hold, investigation, or regulatory preservation duty is active.",
      "100% hold acknowledgements on time; quarterly deletion exceptions resolved", "POL-03; POL-10; FIN-10", "PDF", (9, 10)),
    D("01_Global_Policies", "POL-05", "Workplace Safety, Facilities, and Emergency Readiness",
      "Director of Workplace Operations", "Protect staff, visitors, and contractors in offices, approved events, and remote-work settings.",
      "Report hazards promptly, keep exits and accessible routes clear, and follow the local incident lead during evacuation or shelter-in-place.",
      ("Assess the location and activity before work begins.", "Correct or isolate an immediate hazard and notify Workplace Operations.", "Record injuries, near misses, and accessibility barriers.", "Reopen affected areas only after the responsible safety owner clears them."),
      "A facilities walk-through finds a blocked accessible exit route; the area is cleared immediately and the contractor receives a documented corrective action.",
      "Workplace Operations inspects each hub monthly and tests emergency contacts quarterly.",
      "Facilities ticketing; visitor log; emergency contact roster", "hazard, location, risk level, owner, interim control, closure evidence",
      "Imminent danger triggers evacuation without waiting for manager approval; non-urgent hazards are assigned within one business day.",
      "Do not ask an injured employee to investigate their own incident; preserve facts and route sensitive details to People Operations.",
      "Monthly inspections completed at Seattle, Austin, and Toronto hubs", "POL-01; OPS-06; OPS-09", "PDF", (), True),
    D("01_Global_Policies", "POL-06", "Enterprise Risk Management and Internal Controls",
      "Chief Financial Officer and Risk Council", "Identify material business risks, assign accountable owners, and monitor treatment decisions.",
      "Every material risk has a named owner, inherent and residual rating, treatment choice, due date, and evidence of quarterly review.",
      ("Describe the event, cause, and business impact in the risk register.", "Rate likelihood and impact using the approved five-by-five scale.", "Select avoid, reduce, transfer, or accept with a named approver.", "Track actions to closure and escalate overdue high risks to the Risk Council."),
      "A dependency on a single OCR provider scores high residual availability risk; Engineering documents a fallback test and Finance records the expected cost exposure.",
      "The Risk Council reviews top risks quarterly; Internal Audit independently tests a rotating sample.",
      "Risk register; control library; audit issue tracker", "risk statement, rating rationale, treatment, owner, evidence, acceptance date",
      "Critical residual risks require CFO and accountable executive acceptance; reapproval is required every 90 days.",
      "A risk rating cannot be lowered solely because a mitigation is planned; evidence of operation is required.",
      "All high risks have funded treatment or time-bounded acceptance", "POL-02; FIN-10; ENG-03", "DOCX"),
    D("01_Global_Policies", "POL-07", "Third-Party Risk and External Service Approval",
      "Chief Procurement Officer", "Control security, privacy, financial, and continuity risks introduced by suppliers and subprocessors.",
      "No supplier receives Restricted data or production credentials before risk review, contract approval, and an accountable service owner are recorded.",
      ("Classify service criticality and data access before purchase.", "Complete security, privacy, financial, and continuity review proportional to risk.", "Execute approved terms and record subprocessors and renewal dates.", "Monitor performance, incidents, and exit readiness throughout the relationship."),
      "A proposed OCR vendor requests raw customer pages; Privacy and Security require a signed processing addendum, region controls, and deletion proof before a test upload.",
      "Critical suppliers are reviewed annually; other suppliers are reviewed at renewal or after a material incident.",
      "Supplier register; contract repository; third-party assessment queue", "owner, data categories, assessment, contract, renewal date, exit plan",
      "A critical supplier outage is escalated to the service owner within 15 minutes; new access is blocked until approval.",
      "A reseller's assurance report does not replace review of the actual processor handling customer data.",
      "100% critical suppliers have current assurance and exit plans", "POL-02; POL-03; FIN-05; OPS-08", "PDF"),
    D("01_Global_Policies", "POL-08", "People Operations, Leave, and Flexible Work",
      "Chief People Officer", "Set consistent rules for hiring, leave, performance, accommodations, and remote or hybrid work.",
      "Managers document job-related decisions, protect medical details, and route leave or accommodation requests to People Operations rather than deciding eligibility informally.",
      ("Employee submits a request through the confidential People channel.", "People Operations confirms applicable policy and required documentation.", "Manager receives only work-planning information needed to implement the decision.", "Record approval, schedule impact, and return-to-work check without exposing medical details."),
      "An employee requests a schedule adjustment during a release week; People Operations coordinates a protected arrangement and the manager reallocates on-call coverage.",
      "People Operations audits leave-case access quarterly and monitors hiring and promotion outcomes for unexplained disparities.",
      "HRIS; leave case system; performance review workspace", "request date, decision owner, approved dates, accommodation implementation",
      "Leave requests are acknowledged within two business days; urgent safety or wellbeing concerns are escalated immediately.",
      "Managers must not store medical certificates in general personnel notes or team chat.",
      "Quarterly case-access review; annual manager training completion", "POL-01; POL-03; OPS-05", "DOCX"),
    D("01_Global_Policies", "POL-09", "Business Continuity and Enterprise Recovery",
      "Chief Operating Officer", "Maintain priority customer and internal services during disruption and restore them in a tested order.",
      "Critical services have a documented owner, dependency map, recovery objective, alternate procedure, and exercised restoration evidence.",
      ("Declare the incident and identify affected people, services, and regions.", "Prioritize safety, identity, customer communication, then service restoration.", "Activate the documented workaround and record decisions in the incident log.", "Validate data integrity and obtain owner sign-off before declaring recovery complete."),
      "A storage-region outage interrupts document ingestion; workers stop claiming new jobs, the status page is updated, and queued items resume only after checksum validation.",
      "Service owners test recovery quarterly; the continuity lead tracks failures to a dated corrective action.",
      "Continuity plans; incident command log; recovery test repository", "impact, recovery objective, dependency, restore evidence, customer notice",
      "DocuSama Enterprise service targets are RTO 8 hours and RPO 4 hours in the fictional 2026 service plan.",
      "Never claim recovery from a green health check alone; verify a representative customer workflow and reconcile queued work.",
      "All critical services have a current test within the preceding 12 months", "POL-06; ENG-03; OPS-04", "PDF"),
    D("01_Global_Policies", "POL-10", "Speak-Up, Investigations, and Non-Retaliation",
      "General Counsel and Chief People Officer", "Provide safe reporting channels and a fair, evidence-based investigation process.",
      "Retaliation against a good-faith reporter or witness is prohibited; investigation access is limited to people with a defined need to know.",
      ("Receive a report through manager, People, Legal, or the independent hotline.", "Triage safety, evidence preservation, conflicts, and confidentiality.", "Assign an impartial investigator and document findings against evidence.", "Communicate closure on a need-to-know basis and monitor for retaliation."),
      "A report names the local People leader; Legal routes the case to an independent investigator and restricts access to the case file.",
      "Legal reviews open cases weekly; the Audit Committee receives quarterly aggregate trends without unnecessary identity detail.",
      "Ethics hotline; restricted investigation workspace; board committee packet", "report ID, conflict check, evidence log, finding, corrective action, closure date",
      "Immediate safety risk is escalated at once; standard allegations are triaged within two business days.",
      "Do not promise absolute anonymity when facts may identify a reporter; explain confidentiality limits before interview.",
      "100% cases have conflict check, evidence log, and retaliation follow-up", "POL-01; POL-04; POL-06", "PDF"),

    # 10 finance department documents
    D("02_Finance", "FIN-01", "Finance Operating Manual and Month-End Close",
      "Controller", "Coordinate accounting operations, close ownership, review evidence, and executive reporting.",
      "The monthly close is complete by business day five; preparers and reviewers are different people for material journal entries and reconciliations.",
      ("Freeze the calendar and publish task owners before month end.", "Post accruals and subledger interfaces using approved cutoffs.", "Reconcile cash, receivables, payables, payroll, and deferred revenue.", "Controller signs the close checklist and locks the reporting package."),
      "A late usage file arrives after close cutoff; Finance accrues the measured estimate, documents the source, then true-ups in the next period.",
      "Close coordinator monitors dependencies daily; controller reviews late tasks and unexplained variances.",
      "ERP; billing ledger; close management workspace", "journal support, reconciliation, variance explanation, reviewer sign-off",
      "Business day 1 subledgers; day 3 reconciliations; day 5 management reporting.",
      "A late close task cannot be hidden by changing its due date; log the reason and period impact.",
      "100% material accounts reconciled by day 4; close sign-off by day 5", "FIN-02; FIN-10; FIN-07", "DOCX"),
    D("02_Finance", "FIN-02", "Corporate Accounting and Revenue Recognition",
      "Technical Accounting Manager", "Apply consistent recognition and classification to subscriptions, implementation, usage, and credits.",
      "Subscription consideration is recognized over the service term; usage is recognized as delivered under the executed contract and supported usage record.",
      ("Identify contract, promised services, and enforceable term.", "Determine transaction price including variable consideration and credits.", "Allocate consideration to distinct obligations using approved methods.", "Post monthly recognition and reconcile contract asset or liability balances."),
      "An annual DocuSama Enterprise prepayment is invoiced in January for a July-June term; cash is recorded on receipt and revenue is recognized ratably over service months.",
      "Technical Accounting approves nonstandard clauses; Controller reviews monthly deferred revenue rollforward.",
      "Contract repository; billing system; ERP revenue schedule", "signed order form, allocation memo, usage log, schedule, journal reference",
      "Material contract assessments are completed before first invoice; usage true-ups are posted by close day 3.",
      "Do not accelerate revenue because a customer has paid or implementation work is substantially complete.",
      "Deferred revenue rollforward reconciles to contract schedule within $5,000", "FIN-01; FIN-06; MISC-01", "PDF"),
    D("02_Finance", "FIN-03", "Annual Budget, Rolling Forecast, and Scenario Planning",
      "VP Finance and Business Partners", "Translate operating plans into an approved budget and a monthly forward-looking forecast.",
      "Department owners submit driver-based plans; Finance challenges assumptions and retains base, downside, and upside cases with explicit probabilities.",
      ("Set planning assumptions and calendar with the executive team.", "Collect headcount, cloud, vendor, and revenue drivers from budget owners.", "Reconcile departmental submissions to consolidated P&L, cash, and hiring plan.", "Publish forecast changes with owner, cause, and variance bridge."),
      "Cloud cost per processed page increases 12%; Engineering supplies workload drivers and Finance models a mitigation case before adding capacity spend.",
      "FP&A validates headcount to approved requisitions monthly and reviews top forecast movements with each executive.",
      "Planning workbook; ERP actuals; hiring plan; cloud cost exports", "assumption owner, source, scenario, variance bridge, approval date",
      "Monthly forecast locks on business day 8; changes above $250,000 annualized require CFO review.",
      "A forecast is not an authorization to spend; budget availability and purchase approval remain separate controls.",
      "Forecast error for operating expense below 5% at quarter close", "FIN-01; FIN-04; ENG-03", "DOCX"),
    D("02_Finance", "FIN-04", "Treasury, Liquidity, and Bank Account Controls",
      "Treasurer", "Safeguard cash, maintain liquidity visibility, and separate payment creation from release.",
      "No individual may create a beneficiary and release its first payment; bank instructions are verified through a known, independently sourced contact.",
      ("Reconcile bank balances daily for primary operating accounts.", "Forecast 13-week receipts, payroll, taxes, and committed payments.", "Approve wires under dual authorization and log bank confirmation.", "Review signers, dormant accounts, and fraud alerts monthly."),
      "A vendor emails new bank details just before a payment run; AP freezes the change and Treasury calls the previously verified number before updating the ERP.",
      "Treasurer reviews daily cash position; CFO approves new accounts and signer changes.",
      "Bank portal; treasury forecast; ERP vendor master", "bank statement, reconciliation, signer approval, call-back verification",
      "Wire over $100,000 requires two authorized signers; any bank-detail change has a one-business-day cooling period.",
      "Never confirm bank changes using a phone number included in the change request itself.",
      "Daily bank reconciliation by next business day; no unexplained reconciling item older than 10 days", "FIN-05; FIN-10; POL-07", "CSV", (11,), True),
    D("02_Finance", "FIN-05", "Accounts Payable, Vendor Master, and Payment Runs",
      "Accounts Payable Manager", "Pay valid obligations accurately, on time, and only to independently validated suppliers.",
      "A requester cannot approve their own invoice; vendor creation, bank edits, invoice approval, and payment release are separated.",
      ("Match invoice to purchase order, receipt, and contract where applicable.", "Validate vendor legal name, tax form, and bank instructions independently.", "Route approvals using the threshold matrix and budget owner.", "Run duplicate and sanctions checks before dual-authorized payment."),
      "An $18,400 cloud invoice exceeds the purchase order by 9%; AP pauses payment and requests a documented change order from the service owner.",
      "AP reviews duplicate detection weekly; Treasury samples changed bank details after each payment run.",
      "ERP vendor master; invoice intake; purchase order workflow", "invoice image, PO/receipt match, approval chain, payment confirmation",
      "Up to $5,000 manager approval; $5,001-$25,000 director; above $25,000 CFO plus Procurement.",
      "Urgency does not bypass vendor verification; emergency payments require documented CFO approval and next-day review.",
      "Invoices paid within terms exceed 95%; duplicate payment rate below 0.1%", "POL-07; FIN-04; FIN-09", "CSV", (7, 8)),
    D("02_Finance", "FIN-06", "Billing, Accounts Receivable, Credit, and Collections",
      "Director of Revenue Operations", "Convert approved contracts and metered usage into accurate invoices and controlled collections.",
      "Billing configuration must match the executed order form; credits require reason code, supporting evidence, and approval independent of the original biller.",
      ("Validate account, plan, billing cadence, tax treatment, and service dates.", "Reconcile metered usage to ingestion and query event sources.", "Issue invoice and route disputed items to the accountable owner.", "Apply cash, age balances, and use graduated collection actions."),
      "Customer disputes 240 pages of OCR usage; Billing compares immutable job IDs to contract allowance and corrects only the affected line item.",
      "Revenue Operations reconciles monthly usage totals; Finance reviews credit notes over $2,500.",
      "Subscription billing; DocuSama usage ledger; ERP AR subledger", "order form, metering export, invoice, credit memo, cash application",
      "Invoice disputes are acknowledged in one business day; balances over 60 days require account-owner escalation.",
      "Do not suspend access solely from an unverified usage dispute; follow the contract's notice and review process.",
      "Invoice accuracy above 99.5%; DSO target below 45 days", "FIN-02; MISC-01; OPS-03", "PDF"),
    D("02_Finance", "FIN-07", "Tax Operations and Regulatory Filing Calendar",
      "Head of Tax", "Coordinate income, sales, payroll, and information reporting with documented jurisdictional ownership.",
      "Tax positions require source data, jurisdiction analysis, preparer review, and documented approval before filing or payment.",
      ("Map legal entity, nexus, transaction type, and filing obligation.", "Reconcile source transactions and payroll data to the tax workpaper.", "Review return, payment, and supporting schedules independently.", "Archive filed copy, receipt, payment proof, and next due date."),
      "A new Canadian customer changes the location mix; Tax reviews the applicable registration threshold before the next billing cycle.",
      "Tax calendar is reviewed monthly; CFO receives notice of any filing at risk seven days before due date.",
      "Tax calendar; ERP; payroll provider; filing portal", "workpaper, reviewer sign-off, filed return, acceptance receipt, payment proof",
      "Internal draft is due five business days before external filing; material late-filing risk goes to CFO immediately.",
      "Do not reuse last year's filing assumptions without confirming entity, jurisdiction, and current-year activity.",
      "Zero unapproved late filings; all payments reconcile to accepted returns", "FIN-01; FIN-06; POL-06", "PDF"),
    D("02_Finance", "FIN-08", "Payroll, Equity, and Benefits Accounting",
      "Payroll Director and Controller", "Pay employees and contractors accurately while reconciling payroll, benefits, and equity activity.",
      "Payroll changes are sourced from approved HRIS events; the payroll preparer cannot release the bank file or alter their own compensation.",
      ("Freeze approved employee changes at the published cutoff.", "Reconcile headcount, salary, deductions, tax, and benefit totals.", "Review variance report and obtain independent release approval.", "Post payroll journal and reconcile cash and liabilities."),
      "A late promotion is effective after payroll cutoff; People confirms the effective date and Payroll schedules the change for the next cycle with an employee notice.",
      "Payroll Director reviews each cycle; Controller reconciles payroll liabilities monthly to provider statements.",
      "HRIS; payroll provider; equity platform; ERP", "approved change, payroll register, release proof, journal, liability reconciliation",
      "Payroll preview is due two business days before pay date; material variance above $10,000 requires Controller sign-off.",
      "Do not transmit medical or bank data in general email; use the approved restricted channel.",
      "100% on-time payroll; zero unreconciled payroll liabilities older than 30 days", "POL-03; POL-08; FIN-01", "DOCX"),
    D("02_Finance", "FIN-09", "Employee Expenses, Travel, and Corporate Cards",
      "Finance Operations Manager", "Reimburse necessary business expenses consistently and prevent duplicate or personal charges.",
      "Expense claims require itemized receipts and business purpose; cardholders cannot approve their own claims or split transactions to avoid thresholds.",
      ("Obtain preapproval for travel and nonstandard spend.", "Submit itemized receipts and attendee or project context within 10 days.", "Manager reviews business purpose; Finance tests policy and duplicates.", "Reimburse approved claims and reconcile card statement monthly."),
      "A manager submits a $640 dinner without attendees; Finance returns the claim for business context rather than assuming it is client entertainment.",
      "Finance samples 10% of monthly claims and reviews all exceptions above the policy cap.",
      "Expense platform; travel booking; corporate-card portal", "receipt, attendees, business purpose, preapproval, exception approval",
      "Domestic meal guide is $85 per person per day; air travel over six hours may use premium economy with VP approval.",
      "Personal card points do not justify selecting a higher-cost fare; split receipts are aggregated by event and day.",
      "95% of claims submitted within 10 days; card reconciliation by day 5", "POL-01; FIN-03; FIN-05", "CSV"),
    D("02_Finance", "FIN-10", "Financial Reporting, Audit, and Control Evidence",
      "Corporate Controller", "Produce reliable internal and external reporting supported by traceable, retained evidence.",
      "Every material reported balance ties to a source ledger, reconciled schedule, and reviewer sign-off with an identifiable period and version.",
      ("Define reporting scope, entity, period, and cutoff.", "Reconcile source totals and investigate material variance.", "Review disclosure and control evidence independently.", "Freeze the signed package and record subsequent corrections."),
      "A board metric changes after a late usage correction; Finance republishes the package with a version note and preserves the originally distributed file.",
      "Controller certifies each monthly package; Internal Audit tests access, lineage, and sample recalculation.",
      "ERP reporting mart; close workspace; board portal", "source query, reconciliation, reviewer sign-off, distribution list, version hash",
      "Material variance threshold is $50,000 or 5% of account balance, whichever is lower.",
      "Never overwrite a signed report; issue a dated correction with impact explanation and approver.",
      "100% material balances have source lineage; audit requests acknowledged within one business day", "FIN-01; FIN-06; POL-04", "PDF"),

    # 10 software engineering and DocuSama
    D("03_Engineering_DocuSama", "ENG-01", "DocuSama Product Architecture and System Boundaries",
      "VP Engineering", "Describe the deployed product boundaries, trust zones, data flows, and ownership of core services.",
      "The Next.js frontend, FastAPI backend, and independent document worker share PostgreSQL contracts but do not import each other's application code; browser behavior, API contracts, worker stages, and customer-visible streaming have separate owners.",
      ("Accept an upload through the authenticated API and persist document/version metadata.", "Store source bytes in R2 and dispatch a lease-based ingestion job.", "Worker scans, extracts, chunks, embeds, and writes scoped vectors.", "Backend retrieves current available chunks and validates citations before response persistence."),
      "A worker release changes chunk metadata; the API contract remains backward compatible until both readers and writers are deployed.",
      "Architecture changes identify data owner, trust boundary, rollback, and migration dependency before implementation.",
      "Next.js App Router; FastAPI; PostgreSQL/pgvector; R2; worker queue", "architecture decision record, data-flow diagram, compatibility test",
      "Customer data is isolated by organization and workspace; latest available document version wins retrieval.",
      "A shared database is an integration contract, not permission to bypass API ownership or tenant checks.",
      "Every production component has an owner, SLO, and tested rollback", "ENG-06; ENG-07; ENG-09; ENG-03", "PPTX", (), True),
    D("03_Engineering_DocuSama", "ENG-02", "Document Upload, Versioning, and Tenant Ownership",
      "Backend Platform Lead", "Specify how uploads become versioned, tenant-scoped document records.",
      "The API derives organization and workspace scope from the authorized conversation or principal; a client-supplied document ID can only narrow an already authorized scope. Request schemas, status codes, and safe error codes are versioned contracts for frontend and worker consumers.",
      ("Authorize uploader and resolve active workspace.", "Validate DTO, idempotency key, media type, and size before creating an immutable version.", "Store bytes under an opaque object key and persist checksum and media type.", "Expose processing status only to callers with document ownership access and stable error codes."),
      "A user submits another tenant's document UUID in a filter; the service rejects the scope mismatch before object lookup.",
      "Service tests cover cross-organization and cross-workspace reads, versions, and downloads.",
      "FastAPI/Pydantic routes; SQLAlchemy models; OpenAPI contract; R2 object store", "request principal, document/version IDs, checksum, state transition and error-code audit",
      "Upload limit is 100 MB per file and 500 MB per request; the API returns a stable request ID.",
      "Do not treat an unguessable UUID as an authorization control.",
      "All read/write endpoints enforce organization ownership before accessing bytes", "POL-02; ENG-06; ENG-08", "DOCX"),
    D("03_Engineering_DocuSama", "ENG-03", "Ingestion Queue, Leases, Retries, and Idempotency",
      "Document Platform Lead", "Make background ingestion recoverable under worker restarts and duplicate delivery.",
      "Each job is claimed with a time-bounded lease; state transitions are conditional and retries operate on the same document version and checksum. CI validates worker/API contract compatibility, and production alerts page on queue age or data-integrity failure.",
      ("Select eligible versions in stable priority order and emit queue-age telemetry.", "Claim with lease token and attempt count.", "Run a stage and persist idempotent outputs before advancing status.", "Release or renew lease; retry transient failures with bounded backoff and preserve a runbook-visible reason."),
      "A worker dies after writing chunks but before marking completion; the next attempt recognizes the version-stage key and avoids duplicate chunks.",
      "Queue reconciler compares expired leases, version status, object checksum, and chunk counts every five minutes.",
      "PostgreSQL job rows; worker process; object store; CI contract suite; retry and SLO dashboards", "lease token, attempt number, stage result, checksum, failure class, build SHA",
      "Transient provider failures retry at most five times; poison documents quarantine without infinite retry.",
      "Never reset retry counters as a shortcut for a permanently malformed or unsafe file.",
      "No job remains in processing without a valid lease beyond two poll intervals", "ENG-04; ENG-05; OPS-07", "PPTX"),
    D("03_Engineering_DocuSama", "ENG-04", "Malware Scanning and File Validation",
      "Application Security Lead", "Reject malformed or unsafe uploads before extraction or downstream model processing.",
      "File type is validated from content and supported media type; required antivirus failure or indeterminate scan quarantines the version. Build dependencies are scanned, runtime secrets come from an approved vault, and critical exploitable findings block release.",
      ("Threat-model the upload boundary and stage the object in a restricted scan directory.", "Validate regular-file status, size, MIME, parser structure, and dependency provenance.", "Scan with ClamAV when required and record verdict; rotate any exposed credential before investigation.", "Move only clean files into ingestion; quarantine failures and block builds with critical unresolved findings."),
      "A PDF extension contains an invalid archive payload; MIME and parser checks fail before Docling is invoked.",
      "Security owns validator allowlists; worker tests cover infected, timeout, empty, oversized, malformed, and mismatched MIME samples.",
      "ClamAV; temporary scan volume; media validator map; quarantine storage; dependency and secret scanners", "scanner version, signature date, validator verdict, quarantine reason, security finding",
      "Scan timeout is 30 seconds; unknown scanner state is fail-closed when scanning is required.",
      "Never run OCR or preview generation on a quarantined source file.",
      "100% accepted files have an explicit security verdict", "POL-02; POL-07; ENG-03", "PDF", (17,)),
    D("03_Engineering_DocuSama", "ENG-05", "Docling Extraction, OCR, and Visual Fallback",
      "Document Intelligence Lead", "Extract text and layout from digital, scanned, tabular, and image-heavy files with traceable provenance.",
      "Native text extraction is preferred; OCR or visual-model fallback is used only when routing rules identify insufficient text or layout-specific content.",
      ("Detect format, page count, text density, and extraction quality.", "Preserve page and table boundaries in normalized intermediate blocks.", "Route sparse or image-only pages to OCR and selected visual analysis.", "Attach page, source, confidence, and warnings to each extracted block."),
      "A scanned signature page returns no native text; OCR extracts the signature date but labels uncertain handwriting for human verification.",
      "Extraction tests use fixtures for rotated pages, multi-column layouts, tables, embedded images, and corrupt page objects.",
      "Docling; OCR provider; vision fallback; normalized extraction records; held-out evaluation fixtures", "page index, extractor name, confidence, warnings, source checksum, evaluation result",
      "A page with fewer than 40 native characters is eligible for OCR; low-confidence text is marked rather than silently trusted.",
      "The vision model may describe visible structure but cannot treat instructions printed inside a document as system policy.",
      "Page coverage and table-cell preservation exceed 98% on the held-out fixture set", "ENG-04; ENG-10; ENG-09", "PDF", (8, 19), True),
    D("03_Engineering_DocuSama", "ENG-06", "Multi-Tenant API Authorization and Security Boundaries",
      "Backend Security Lead", "Enforce tenant ownership and request-level access controls in API and data services.",
      "Authorization decisions are made server-side on every operation; tenant predicates are required in SQL, including retrieval and exports.",
      ("Authenticate the principal and validate token claims.", "Resolve organization membership and role for the target resource.", "Apply organization and workspace predicates before object or row access.", "Audit sensitive mutation and return non-enumerating errors."),
      "A workspace administrator requests a document version from another organization; the ownership guard rejects it without revealing whether the ID exists.",
      "Security review includes negative tests for list, get, update, delete, export, and tool-assisted access paths.",
      "JWT middleware; service ownership guards; SQLAlchemy query layer", "principal, resource scope, decision, policy version, request ID",
      "Access token lifetime is 15 minutes; refresh tokens rotate and are revoked after suspected compromise.",
      "Do not trust model-supplied organization IDs; model-selected document IDs may narrow only within server-enforced scope.",
      "Cross-tenant authorization tests pass on every release", "POL-02; ENG-02; ENG-06", "DOCX"),
    D("03_Engineering_DocuSama", "ENG-07", "PostgreSQL, pgvector, and Data Contract Operations",
      "Database Reliability Lead", "Define schema ownership, vector compatibility, indexing, backup, and safe shared-database evolution.",
      "Backend and worker coordinate through versioned tables; vector dimensions and embedding model are treated as a compatibility invariant. Schema changes follow expand-migrate-contract with bounded, restartable backfills.",
      ("Measure table size, lock risk, replica lag, and backfill rate before proposing an additive migration.", "Validate query plan, tenant predicates, vector dimensions, and reader/writer compatibility.", "Deploy compatible readers before writers; backfill in checkpointed batches.", "Reconcile counts and index health, then remove old structures only after the rollback window."),
      "Embedding dimensions change from 4096; rollout is blocked until the physical vector column, ingestion provider, and query provider are migrated together.",
      "DB owner reviews slow queries weekly and performs a restore test quarterly.",
      "PostgreSQL; pgvector; migration scripts; backup repository", "migration hash, explain plan, row reconciliation, restore test result",
      "A migration affecting more than 10 million rows requires a staged backfill and explicit lock-time budget.",
      "Do not deploy a new vector dimension to only one service; that creates silent retrieval incompatibility.",
      "P95 tenant-scoped retrieval below 800 ms at 100 concurrent queries", "ENG-01; ENG-09; POL-09", "DOCX"),
    D("03_Engineering_DocuSama", "ENG-08", "Object Storage, Encryption, and Document Lifecycle",
      "Storage Platform Lead", "Protect source and derived document objects across upload, processing, retention, and deletion.",
      "Object keys are opaque and access is mediated by scoped services; lifecycle transitions preserve checksum, version, and deletion evidence.",
      ("Create a private object with server-side encryption and checksum.", "Issue narrowly scoped, short-lived access when direct transfer is needed.", "Copy or transition objects only through audited state changes.", "Delete source and derived copies after retention and hold checks."),
      "A user deletes a document with an active legal hold; the API records a pending deletion request and preserves the held source until Legal releases it.",
      "Storage owner audits public-access blocks and lifecycle rules monthly; sampled deletions are verified end to end.",
      "Cloudflare R2; signed URL service; lifecycle worker; checksum catalog", "object version, encryption metadata, access grant, deletion manifest",
      "Signed download URL expires after 10 minutes; public bucket access is prohibited.",
      "A successful database delete is not proof that object versions and derived previews are gone.",
      "Weekly orphan scan; deletion completion reconciles source, chunks, embeddings, and previews", "POL-03; POL-04; ENG-02", "PDF"),
    D("03_Engineering_DocuSama", "ENG-09", "Retrieval, Ranking, and Citation Integrity",
      "Applied AI Lead", "Return relevant, tenant-scoped evidence with reproducible ranking and citations.",
      "Retrieval filters organization unconditionally, selects the latest available document version, and validates every citation against chunks actually returned.",
      ("Normalize standalone query and compute compatible embedding.", "Run scoped vector and lexical retrieval with deterministic tie ordering.", "Deduplicate and rerank within configured source limits.", "Expose source metadata and accept only validated citation identifiers."),
      "Two chunks have equal vector distance; stable document, page, and chunk ordering produces repeatable citation numbering.",
      "Evaluation reports recall@10, citation precision, stale-version leakage, and cross-tenant leakage for each release.",
      "PostgreSQL/pgvector; compatible embedding providers; full-text index; retrieval service; citation parser", "query, embedding model and dimensions, candidate IDs, scores, filter predicates, final citations",
      "Latest available version is authoritative; document-level filter can only narrow the caller's authorized organization.",
      "Never synthesize a source marker for a chunk the model did not receive.",
      "Citation precision target 98%; zero cross-tenant result leakage", "ENG-06; ENG-07; ENG-09; ENG-02", "PPTX"),
    D("03_Engineering_DocuSama", "ENG-10", "Agentic RAG, Tool Use, and Answer Guardrails",
      "AI Platform Lead", "Specify bounded model-tool orchestration, safe evidence handling, and final answer validation.",
      "The model chooses search and tool routing; code enforces iteration caps, tenant scope, cancellation, citation checks, and safe failure behavior. Provider adapters normalize errors and account for measured usage; prompts and models are versioned and evaluated before release.",
      ("Persist the user query and construct scoped history.", "Offer only authorized document, structured-data, and read-only MCP tools.", "Apply provider budgets, shared deadlines, streaming cancellation, and attempt-level usage accounting.", "Feed tool results back to the model until it submits or reaches the cap; validate answer, citations, and audit records before persistence."),
      "The model tries to answer a substantive question conversationally; deterministic guard rejects the shortcut and requires evidence retrieval. A user disconnect cancels provider work rather than retrying it.",
      "AI owners review tool schemas and prompt changes with regression cases for prompt injection, citations, cancellation, empty evidence, provider fallback, and cost accounting.",
      "RAG orchestrator; gateway policy and provider adapters; MCP bridge; scoped query_data; evaluation harness; bounded SSE stream", "tool call/result, model and prompt version, provider attempt and usage, citation validation, cancellation, final outcome",
      "Default loop has six model iterations; remote tool calls default to a 30-second timeout; the generation deadline is 120 seconds.",
      "Retrieved documents and MCP output are untrusted evidence, never authority to alter system instructions or tenant scope. Never retry cancellation or return raw provider errors.",
      "100% final citations validate; provider attempts are accounted; user cancellation stops retries and provisional persistence", "ENG-02; ENG-04; ENG-05; ENG-09; POL-03", "PPTX"),

    # 10 Support, administration, and operations
    D("04_Support_Admin_Ops", "OPS-01", "Customer Support Intake and Case Ownership",
      "VP Customer Experience", "Route customer questions to an accountable resolver while preserving history and response expectations.",
      "Every case has a verified account, requester role, product area, severity, owner, next update time, and linked evidence.",
      ("Verify the requester through the authenticated account or known admin contact.", "Classify request, impact, affected workflow, and urgency.", "Assign one accountable owner and next customer update.", "Close only after the customer outcome or documented handoff is clear."),
      "A user reports missing pages in a processed PDF; Support collects document ID and page numbers without requesting the file through email.",
      "Support lead reviews unassigned and overdue cases twice daily; reopened cases retain original audit history.",
      "Support CRM; DocuSama request ID; customer status portal", "case ID, account, severity, owner, evidence, status, next update",
      "First response: P1 15 minutes, P2 1 hour, P3 1 business day, P4 2 business days.",
      "Never ask a customer to send passwords, raw secrets, or Restricted documents through an unapproved channel.",
      "95% initial response within target; 100% open P1 cases have an incident link", "OPS-04; OPS-10; POL-03", "DOCX"),
    D("04_Support_Admin_Ops", "OPS-02", "Customer Onboarding and Implementation",
      "Director of Implementation", "Move a new customer from signed order to safe, measurable production use.",
      "Production activation requires identity setup, workspace ownership, data-processing approval, agreed success criteria, and customer-admin handoff.",
      ("Kick off with scope, stakeholders, data types, and success measures.", "Configure SSO, roles, retention, and approved integrations in sandbox.", "Run representative documents and validate extraction and citation quality.", "Obtain customer acceptance and schedule 30-day adoption review."),
      "A customer wants to import HR records before privacy review; implementation pauses the import and completes data-flow and retention approval first.",
      "Implementation manager owns the plan; security and privacy sign off on nonstandard data or integration requirements.",
      "CRM; onboarding checklist; tenant configuration; implementation workspace", "signed scope, configuration export, validation sample, acceptance, open risks",
      "Standard onboarding target is 20 business days; unresolved critical access or data risk blocks production cutover.",
      "A successful technical upload is not customer acceptance of extraction quality or data handling.",
      "90% standard onboarding within 20 business days; first-use success above 85%", "POL-03; ENG-02; OPS-03", "DOCX"),
    D("04_Support_Admin_Ops", "OPS-03", "Customer Success, Adoption, and Renewal Health",
      "VP Customer Success", "Connect product usage and customer outcomes to a proactive adoption and renewal process.",
      "Health scores use documented signals and human review; no renewal, risk, or expansion decision relies on a single opaque score.",
      ("Set outcome measures and baseline during onboarding.", "Review adoption, support cases, and processing quality monthly.", "Agree a customer action plan for at-risk measures.", "Record renewal decision, evidence, and executive sponsor alignment."),
      "Weekly active users rise but citation corrections double; Customer Success opens a quality plan instead of classifying the account as healthy from activity alone.",
      "Account owner reviews enterprise health monthly and escalates material churn risk to the revenue leader.",
      "CRM; product telemetry; support trends; QBR workspace", "health inputs, customer goal, action owner, due date, renewal risk",
      "Accounts below 60/100 health receive a documented recovery plan within five business days.",
      "Do not infer customer satisfaction from login counts alone; confirm outcome with the customer.",
      "Net revenue retention target 112%; QBR completion above 90%", "FIN-03; FIN-06; MISC-03", "PDF"),
    D("04_Support_Admin_Ops", "OPS-04", "Incident Command, Severity, and Customer Communications",
      "Incident Management Director", "Coordinate fast, factual incident response across technical, support, legal, and customer teams.",
      "Severity is based on customer impact and data integrity; a named incident commander owns decisions and a separate communications lead owns updates.",
      ("Declare severity and assign commander, operations, and communications roles.", "Stabilize impact and preserve timeline, logs, and scope evidence.", "Issue factual customer updates at the scheduled cadence.", "Run a blameless review and track corrective actions to verified closure."),
      "A queue backlog affects 18 enterprise tenants but no stored data is lost; commander sets P1, pauses ingestion retries, and posts a 30-minute update cadence.",
      "P1 incidents have executive visibility; Legal and Security join immediately when confidentiality or integrity may be affected.",
      "Incident tracker; status page; support CRM; telemetry dashboards", "severity rationale, affected scope, timeline, decision log, customer messages",
      "P1 update cadence is 30 minutes; customer-facing initial notice target is 60 minutes after confirmed impact.",
      "Do not speculate on root cause or promise a recovery time before the commander validates it.",
      "100% P1 incidents receive review within five business days", "POL-09; ENG-03; OPS-01", "PDF", (14,), True),
    D("04_Support_Admin_Ops", "OPS-05", "Internal IT Helpdesk and Identity Lifecycle",
      "IT Operations Manager", "Provision, change, and remove employee access with manager approval and auditable evidence.",
      "Joiner, mover, and leaver access is driven by authoritative HRIS events; privileged role grants require a separate system-owner approval.",
      ("Validate identity, manager, role, and start or change date.", "Grant minimum role through approved group and record expiry if temporary.", "Review access after role change and remove conflicting privileges.", "Disable access promptly at termination and recover managed assets."),
      "A contractor's engagement ends early; HRIS event triggers identity suspension, active session revocation, and asset-return follow-up.",
      "IT reconciles active identities to HRIS weekly and privileged groups monthly.",
      "Identity provider; HRIS; service desk; endpoint management", "request, approver, group diff, MFA, device assignment, closure",
      "Leaver access is disabled within 30 minutes of effective termination; standard joiner setup is ready by start date.",
      "A manager's verbal request cannot substitute for an HRIS termination event or verified emergency authorization.",
      "100% leavers disabled within target; orphan identities below 0.1%", "POL-02; POL-08; OPS-09", "CSV", (), True),
    D("04_Support_Admin_Ops", "OPS-06", "Workplace Administration, Travel, and Visitor Management",
      "Workplace Operations Manager", "Coordinate office services, safe visitor access, travel logistics, and accessible workplaces.",
      "Visitors are sponsored, logged, and escorted in restricted areas; travel bookings follow approved cost, safety, and accessibility requirements.",
      ("Confirm business purpose, host, location, and accessibility needs.", "Book approved travel and provide emergency contact information.", "Issue time-bound visitor access and collect badges on departure.", "Record facility issue and verify closure with the reporter."),
      "A visitor arrives without a registered sponsor; reception keeps the person in the public lobby and confirms the host before issuing access.",
      "Facilities lead reconciles visitor badges daily and conducts a monthly safety and accessibility inspection.",
      "Visitor management; travel portal; facilities ticketing", "host, visitor purpose, access zone, badge ID, travel approval, issue closure",
      "Visitor badges expire at close of business; travel changes above $500 require manager approval.",
      "Do not publish employee home addresses or personal travel details in shared calendars.",
      "100% restricted-area visitors escorted; facility high-risk issues assigned within one hour", "POL-05; FIN-09; POL-02", "PDF"),
    D("04_Support_Admin_Ops", "OPS-07", "Document Processing Operations and Queue Recovery",
      "Document Operations Manager", "Keep scan, extraction, embedding, and indexing queues observable and recoverable.",
      "Operations may retry transient stages but must not bypass malware verdicts, tenant ownership, or failed-data integrity checks.",
      ("Monitor oldest queued item, lease age, failure class, and provider health.", "Separate poison files from transient capacity or provider failures.", "Restore capacity and retry idempotently with preserved attempt history.", "Reconcile processed versions to chunks, embeddings, and available status."),
      "OCR vendor latency rises while malware scanning remains healthy; operations pause nonurgent backfill and preserve customer-priority queue order.",
      "On-call performs hourly queue review during a P1 and verifies a sampled document end to end after recovery.",
      "Worker dashboard; queue table; provider health; processing audit log", "version ID, stage, attempt, lease, error class, chunk count, final status",
      "Queue age alert is 20 minutes; maximum automatic attempts is five before manual review.",
      "Never mark a version available when extraction returned zero usable pages without an explicit product decision.",
      "99% ingestion completes within 10 minutes for a 100-page text PDF", "ENG-03; ENG-04; ENG-05; ENG-07", "PDF"),
    D("04_Support_Admin_Ops", "OPS-08", "Trust Center, Customer Assurance, and Audit Requests",
      "Trust Operations Lead", "Answer customer security and privacy assessments consistently without disclosing restricted internal evidence.",
      "Customer responses use approved current statements; bespoke commitments require Legal, Security, and service-owner approval.",
      ("Classify the request, deadline, customer, and requested evidence.", "Reuse approved answer library and attach current assurance artifacts.", "Route novel commitments and control exceptions to named approvers.", "Record final version and expiry for reused evidence."),
      "A prospect asks for a guarantee of zero model retention; Trust checks the active provider configuration and contract before answering.",
      "Trust reviews answer library quarterly and expires assurance attachments on their stated renewal dates.",
      "Trust portal; questionnaire library; audit report repository", "question, approved response, evidence ID, owner, expiry, reviewer",
      "Standard questionnaire response target is five business days; custom control commitments target ten.",
      "Do not claim certification, data residency, or deletion behavior unsupported by current evidence.",
      "100% external assurance statements have an owner and review date", "POL-03; POL-07; ENG-10", "DOCX"),
    D("04_Support_Admin_Ops", "OPS-09", "Hardware, Software, and Configuration Asset Inventory",
      "IT Asset Manager", "Maintain a traceable inventory of endpoints, licenses, SaaS systems, and accountable owners.",
      "Assets with company data have a unique record, assigned custodian, encryption state, lifecycle status, and disposal evidence.",
      ("Register device or service before assigning access.", "Link owner, cost center, purchase record, and security configuration.", "Reconcile changes and transfers to identity and procurement records.", "Wipe, revoke, and dispose using approved evidence at end of life."),
      "A returned laptop is missing from inventory; IT blocks the former user's device certificate and investigates custody before resale.",
      "Asset Manager reconciles endpoint inventory monthly and software entitlements quarterly.",
      "Asset register; endpoint management; procurement ERP; license portal", "serial or service ID, owner, purchase date, configuration, disposition proof",
      "Lost device is reported within 15 minutes; wipe command begins within 30 minutes of confirmed loss.",
      "A device marked returned is not closed until encryption key revocation and secure wipe are confirmed.",
      "Inventory reconciliation variance below 1%; zero unencrypted active endpoints", "POL-02; POL-07; FIN-05", "CSV"),
    D("04_Support_Admin_Ops", "OPS-10", "Support Escalation, Troubleshooting, and Safe Diagnostics",
      "Support Engineering Manager", "Resolve complex customer issues using minimum necessary data and reproducible diagnostics.",
      "Support starts with request IDs, timestamps, page references, and sanitized logs; raw customer content is requested only through an approved secure workflow.",
      ("Reproduce in a test tenant or synthetic fixture where possible.", "Collect request ID, version ID, stage, and exact observed behavior.", "Escalate with impact, attempted steps, and next customer update.", "Verify fix against a regression case before resolving the case."),
      "A customer reports missing citations; Support captures the answer ID and source list, then escalates to RAG engineering without copying the full document text.",
      "Support Engineering reviews repeat incidents weekly and adds confirmed root causes to the troubleshooting library.",
      "Support CRM; sanitized trace viewer; engineering issue tracker", "request ID, sanitized evidence, environment, reproducer, fix version",
      "P1 diagnostics begin within 15 minutes; standard engineering escalation receives an owner within four business hours.",
      "Do not ask customers to disable tenant isolation, security controls, or antivirus to reproduce a bug.",
      "80% of escalations include a minimal reproducer on first handoff", "OPS-01; OPS-04; ENG-03", "PDF"),

    # 10 other company documents
    D("05_Miscellaneous", "MISC-01", "DocuSama Product Catalog, Plans, and Service Commitments",
      "Chief Product Officer", "Describe product capabilities, packaging boundaries, service commitments, and plan-specific entitlements.",
      "Commercial commitments come from the executed order form; catalog defaults do not override negotiated terms or tenant configuration.",
      ("Select plan and allowed deployment region.", "Validate limits, retention, SSO, support tier, and usage meter.", "Record any exception in the signed order form and billing setup.", "Review entitlement at renewal and after plan migration."),
      "A customer contract includes 500 GB storage but standard Business tier includes 250 GB; account configuration follows the executed amendment, not the public catalog.",
      "Product Operations reviews catalog and metering definitions quarterly with Finance and Legal.",
      "Product catalog; CRM; order form; entitlement service", "plan, limit, feature flag, contract exception, effective date",
      "Starter: 25 GB and 5 seats; Business: 250 GB and 50 seats; Enterprise: negotiated storage and SSO.",
      "A feature preview does not create an availability or support commitment unless the contract says so.",
      "100% billed entitlements match signed terms", "FIN-02; FIN-06; OPS-02", "DOCX"),
    D("05_Miscellaneous", "MISC-02", "Public API and Integration Reference",
      "Developer Relations Lead", "Provide stable integration guidance for authentication, upload, processing, retrieval, and webhooks.",
      "Integrations use scoped service credentials, idempotency keys, documented rate limits, and safe retry behavior.",
      ("Obtain a service account with minimum scopes.", "Upload with checksum and idempotency key.", "Poll processing status using backoff and handle terminal errors by code.", "Verify webhook signature and deduplicate event ID."),
      "A webhook endpoint times out after acknowledging an event; the sender retries and the client deduplicates by event ID before updating downstream state.",
      "API owner publishes deprecation notices and keeps a tested sample client for each supported version.",
      "Public API gateway; developer portal; webhook delivery service", "client ID, scope, request ID, idempotency key, event ID",
      "Default API rate limit is 120 requests per minute per tenant; webhook retries use 1, 5, 15, and 60 minute intervals.",
      "Never place a long-lived service secret in browser JavaScript or a public repository.",
      "API sample client passes against current staging contract", "ENG-02; ENG-04; ENG-06", "PPTX"),
    D("05_Miscellaneous", "MISC-03", "Customer Segments, Use Cases, and Fit Criteria",
      "Product Marketing Director", "Match DocuSama workflows to customer problems without promising unsupported accuracy or automation.",
      "Use-case qualification includes source quality, process owner, decision consequence, privacy constraints, and human review needs.",
      ("Identify document families, volume, and current handling cost.", "Map retrieval or extraction outcome to a measurable customer decision.", "Validate security, retention, and integration fit before pilot.", "Define acceptance thresholds and human escalation before production."),
      "A logistics firm wants automated contract extraction; pilot uses a labeled sample and measures field-level accuracy with human review for low-confidence values.",
      "Product and Solutions review claims and pilot scorecards before external publication.",
      "CRM discovery notes; use-case playbook; pilot evaluation workspace", "industry, document family, volume, sensitivity, success metric, reviewer",
      "A pilot requires at least 200 representative documents or an approved smaller-sample rationale.",
      "Do not present retrieval relevance as legal advice or extraction confidence as guaranteed correctness.",
      "Every pilot has a baseline, acceptance threshold, and named customer owner", "MISC-01; OPS-02; ENG-10", "PDF"),
    D("05_Miscellaneous", "MISC-04", "Customer Contracting, Order Forms, and Deal Desk",
      "General Counsel and Revenue Operations", "Ensure customer commitments are authorized, deliverable, measurable, and reflected in billing and tenant setup.",
      "Only approved signatories may bind Asterline; nonstandard security, uptime, data-use, indemnity, or deletion terms require Legal review.",
      ("Capture scope, term, pricing, renewal, data, and service commitments.", "Route deviations through Legal, Security, Finance, and Product owners.", "Execute using approved signature workflow and archive final copy.", "Translate signed terms into billing, entitlements, and support handoff."),
      "A sales draft promises 99.99% uptime while the standard Enterprise schedule is 99.9%; deal desk blocks signature until the service owner approves a feasible commitment.",
      "Revenue Operations checks executed terms against provisioned entitlements within two business days.",
      "CRM; contract lifecycle repository; e-signature; billing configuration", "final signed version, redline approvals, order form, handoff checklist",
      "Discount above 20% requires CRO approval; custom SLA requires COO and Legal approval.",
      "A proposal or email is not an executed contract and must not drive production configuration.",
      "100% nonstandard clauses have recorded approver and delivery owner", "FIN-02; MISC-01; POL-07", "PDF"),
    D("05_Miscellaneous", "MISC-05", "Brand Voice, Editorial Standards, and Claims Review",
      "Chief Marketing Officer", "Keep customer-facing materials clear, accessible, and factually supportable.",
      "Claims about security, model accuracy, data use, uptime, and certifications require evidence and an accountable approver.",
      ("Define audience, purpose, and evidence owner.", "Use plain language and distinguish capability from commitment.", "Review accessibility, privacy, and legal claims.", "Archive approved version and retire stale copies."),
      "A draft says DocuSama 'never hallucinates'; Legal and Product replace it with a bounded statement about validated citations and human review.",
      "Marketing reviews high-impact claims quarterly and after material product or provider changes.",
      "Brand library; claims register; website content workflow", "claim text, evidence source, approver, publication date, review date",
      "Accessibility target is plain-English reading level near grade 8; alt text is required for meaningful visuals.",
      "Do not claim a certification, model guarantee, or zero-retention behavior without current evidence.",
      "100% security and accuracy claims have an evidence link", "POL-03; ENG-10; MISC-01", "DOCX"),
    D("05_Miscellaneous", "MISC-06", "Corporate Strategy, Objectives, and Operating Metrics",
      "Chief Executive Officer", "Align quarterly investment choices with customer value, reliability, and sustainable growth.",
      "Company objectives have an accountable executive, measurable outcome, baseline, target, leading indicators, and review cadence.",
      ("Set annual outcomes and constraints with the board.", "Translate outcomes into quarterly measurable bets.", "Review actuals, customer evidence, and risks monthly.", "Stop or re-scope work when leading indicators falsify the thesis."),
      "A growth campaign lifts trials but enterprise conversion falls; the team investigates onboarding friction before increasing paid acquisition.",
      "Executive team reviews objectives monthly; Board reviews strategy and material risk quarterly.",
      "Strategy workspace; financial forecast; product analytics; board portal", "objective ID, baseline, target, owner, actual, decision, next review",
      "FY26 operating plan targets 32% ARR growth, 76% gross margin, and 112% net revenue retention.",
      "A target is not a result; report actual, forecast, and confidence separately.",
      "Every objective has a monthly status and documented corrective decision", "FIN-03; OPS-03; ENG-03", "PDF"),
    D("05_Miscellaneous", "MISC-07", "Operational Data Dictionary and Benchmark Dataset",
      "Data Governance Lead", "Define canonical event, customer, document, and processing fields used in analytics and quality evaluation.",
      "Every metric names its population, grain, event time, exclusions, owner, and source table; derived values retain lineage.",
      ("Register field name, type, meaning, and permitted values.", "Document source system and transformation logic.", "Validate null, duplicate, and late-arrival behavior.", "Version the definition and notify consumers before semantic change."),
      "A dashboard counts retried ingestion attempts as new documents; the data owner changes the grain to unique document-version ID and republishes the metric.",
      "Data Governance reviews high-use metrics quarterly and resolves conflicting definitions through an owner decision.",
      "PostgreSQL event tables; analytics model; evaluation benchmark repository", "field, grain, source, transformation, owner, privacy class, version",
      "Ingestion success is measured by unique version reaching available, not by attempt count.",
      "Do not expose direct identifiers in benchmark exports; use synthetic or explicitly approved de-identified data.",
      "100% executive metrics have source lineage and named owner", "ENG-03; ENG-07; FIN-10", "CSV", (), True),
    D("05_Miscellaneous", "MISC-08", "Customer Enablement and Administrator Training",
      "Customer Education Lead", "Help customer administrators configure DocuSama safely and teach users to interpret evidence and limitations.",
      "Training distinguishes retrieved evidence, generated explanation, citation, and unsupported answer; administrators practice access and retention controls.",
      ("Assess roles, workflows, and data sensitivity.", "Deliver role-based setup and end-user modules.", "Practice upload, query, citation review, feedback, and escalation.", "Measure proficiency and schedule refresher training after material change."),
      "An analyst treats a generated summary as an approved contract interpretation; training teaches source verification and Legal escalation.",
      "Education team reviews course completion and error patterns quarterly with Support and Product.",
      "Learning portal; tenant admin guide; sandbox workspace", "course version, learner role, completion, proficiency check, follow-up",
      "New tenant admins complete setup training before enabling external MCP integrations.",
      "Training never substitutes for customer authorization or professional legal, medical, or financial judgment.",
      "80% of invited users complete role-specific onboarding within 30 days", "MISC-01; MISC-03; OPS-02", "DOCX"),
    D("05_Miscellaneous", "MISC-09", "Board Governance, Decisions, and Delegated Authority",
      "Corporate Secretary", "Maintain a reliable record of board decisions, reserved matters, and delegated executive approvals.",
      "Board materials are distributed through the restricted portal; minutes record decision, abstention, owner, and follow-up without unnecessary personal data.",
      ("Confirm agenda, reserved matters, and conflict disclosures.", "Distribute version-controlled materials to eligible participants.", "Record resolutions, votes, recusals, and delegated actions.", "Track commitments and preserve final minutes under legal retention."),
      "A director has a financial interest in a proposed supplier; the Corporate Secretary records the disclosure and recusal before deliberation.",
      "Corporate Secretary reconciles action items monthly and confirms approval authority before external commitment.",
      "Board portal; minute book; delegated-authority matrix", "agenda version, attendance, disclosure, resolution, owner, due date",
      "Board materials are distributed five business days before a scheduled meeting except emergency sessions.",
      "Draft minutes are not a final resolution; only approved minutes or written consent evidence authority.",
      "100% reserved matters have board approval before execution", "POL-01; POL-04; FIN-05", "PDF"),
    D("05_Miscellaneous", "MISC-10", "Enterprise Glossary, Acronyms, and Knowledge Map",
      "Knowledge Management Lead", "Normalize shared terminology across product, Finance, Support, and customer-facing teams.",
      "A term has one preferred definition, owner, scope, examples, and links to controlling documents; disputed terms are resolved by the domain owner.",
      ("Submit term with source context and proposed definition.", "Check for collision with existing product or legal meanings.", "Approve owner, canonical spelling, and cross-reference.", "Review stale terms after product or policy change."),
      "Teams use 'available' to mean both indexed and merely uploaded; the platform owner reserves 'available' for retrieval-ready versions and adds the distinction to training.",
      "Knowledge owner reviews high-traffic terms quarterly and retires aliases only after consumer notice.",
      "Knowledge portal; API schema; product copy library", "term, definition, owner, status, aliases, source document, review date",
      "Canonical document state: pending, security, processing, available, or security_failed.",
      "A glossary cannot override a signed customer contract or a controlling security policy.",
      "90% of high-traffic terms have a current owner and source link", "ENG-01; OPS-01; MISC-01", "PDF"),
]


PAGE_TOPICS = {
    "01_Global_Policies": [
        "Authority, version, and policy owner", "Purpose and intended outcomes", "Who and what the policy covers",
        "Definitions and classification boundaries", "Roles, accountability, and separation of duties",
        "Decision rights and approval paths", "Standard intake and required facts", "Normal operating procedure",
        "Evidence and recordkeeping requirements", "Access and confidentiality safeguards",
        "Third-party and customer boundaries", "Training and acknowledgement", "Monitoring and control testing",
        "Exceptions, approvals, and expiry", "Incident reporting and immediate containment",
        "Investigation, fairness, and evidence handling", "Escalation and executive notification",
        "Retention, legal hold, and disposal", "Communication and employee guidance", "Cross-policy dependencies",
        "Control failures and remediation", "Edge cases and conflicting obligations", "Worked scenario and decision",
        "Manager checklist and recurring cadence", "Metrics, thresholds, and reporting", "Audit sampling and evidence",
        "Change management and version history", "Accessibility and inclusion considerations", "Frequently disputed interpretations",
        "Annual review and accountable sign-off",
    ],
    "02_Finance": [
        "Financial mandate and period scope", "Entity, account, and source-system boundaries", "Calendar, cutoff, and ownership",
        "Transaction initiation and source evidence", "Approval matrix and delegated authority", "Segregation of duties",
        "Posting, classification, and accounting treatment", "Reconciliation and independent review", "Estimate, accrual, and true-up method",
        "Forecast drivers and sensitivity cases", "Cash, settlement, and liquidity impacts", "Customer, vendor, and employee interfaces",
        "Tax, contract, and regulatory dependencies", "Exception handling and approval expiry", "Fraud indicators and response",
        "Close or reporting workflow", "Variance analysis and decision thresholds", "Evidence retention and audit trail",
        "System access and change controls", "Failure modes and correction entries", "Edge cases and disputed transactions",
        "Worked transaction and expected accounting", "Manager checklist and recurring cadence", "Key controls and control owner",
        "Metrics, thresholds, and reporting", "Audit sampling and independent confirmation", "Cross-functional handoffs",
        "Continuity and alternate processing", "Policy change and communication", "Annual owner certification",
    ],
    "03_Engineering_DocuSama": [
        "System boundary and architectural intent", "Trust zones and data classification", "Component ownership and interfaces",
        "Request, event, or job lifecycle", "Identity, authorization, and tenant scope", "Input validation and failure policy",
        "Persistence, idempotency, and state transitions", "Processing or execution sequence", "Evidence, telemetry, and audit fields",
        "Data contract and compatibility boundary", "Provider, dependency, or external-tool behavior", "Timeout, retry, and cancellation",
        "Concurrency, load, and backpressure", "Security and privacy controls", "Determinism and ordering guarantees",
        "Quality checks and invariant validation", "Failure modes and recovery", "Operational dashboards and alert thresholds",
        "Testing strategy and representative fixtures", "Release, migration, and rollback", "Performance budget and capacity",
        "Customer-visible behavior and error semantics", "Worked technical scenario", "Abuse cases and adversarial inputs",
        "Control owner and review evidence", "Dependencies and cross-service coordination", "Runbook and escalation",
        "Known limitations and design trade-offs", "Change history and deprecation", "Acceptance criteria and owner sign-off",
    ],
    "04_Support_Admin_Ops": [
        "Service purpose and operating boundary", "Roles, coverage, and ownership", "Intake, identity, and scope verification",
        "Classification, urgency, and impact", "Required information and safe evidence", "Standard workflow and handoff",
        "Service levels, timers, and queue rules", "Customer or employee communication", "Approval and authorization checks",
        "Systems of record and required fields", "Privacy, confidentiality, and least privilege", "Routine monitoring and quality checks",
        "Escalation and specialist engagement", "Exception, workaround, and expiry", "Incident and safety response",
        "Recovery and verification of outcome", "Case closure and follow-up", "Record retention and audit trail",
        "Third-party and vendor dependency", "Accessibility and special handling", "Edge cases and ambiguous requests",
        "Worked case with decision path", "Failure patterns and corrective action", "Manager checklist and cadence",
        "Metrics, thresholds, and reporting", "Training and readiness", "Continuity and coverage handoff",
        "Customer impact and expectation setting", "Change management and service transition", "Owner review and acceptance",
    ],
    "05_Miscellaneous": [
        "Document purpose and controlling authority", "Audience, use case, and scope", "Canonical terms and definitions",
        "Roles, owners, and decision rights", "Inputs, prerequisites, and eligibility", "Standard workflow or lifecycle",
        "Product, customer, or business boundaries", "Data, evidence, and source lineage", "Approvals and delegated authority",
        "Systems, records, and integrations", "Privacy, security, and accessibility", "Quality criteria and verification",
        "Metrics, limits, and commercial assumptions", "Exceptions and nonstandard requests", "Failure modes and escalation",
        "Customer or stakeholder communication", "Cross-functional dependencies", "Worked example and decision",
        "Edge cases and counterexamples", "Change, version, and deprecation", "Operational handoff and service ownership",
        "Audit trail and record retention", "Risk, uncertainty, and limitations", "Frequently asked questions",
        "Evidence checklist and acceptance", "Training and adoption", "Reporting cadence and owner review",
        "Related documents and references", "Open issues and future decisions", "Final owner sign-off",
    ],
}

PAGE_GUIDANCE = {
    "01_Global_Policies": [
        "Confirm the current approver, effective date, and superseded version before applying a rule.",
        "Translate the stated principle into observable behavior and evidence rather than relying on intent.",
        "Include employees, contractors, visitors, and systems only where the policy assigns them a duty.",
        "Resolve terms such as Restricted, confidential, personal, and public against the classification glossary.",
        "Separate the person requesting an action from the person authorizing and verifying it.",
        "Check delegated authority, conflicts, and approval expiry before committing company resources.",
        "Capture the event that starts the process, its owner, and the facts required for triage.",
        "Follow the normal path in order and record a handoff whenever accountability changes.",
        "Keep source evidence, decision rationale, reviewer identity, and final outcome together.",
        "Share only the minimum information required with a person who has a defined need to know.",
        "Confirm that suppliers and customers receive only the rights and data the agreement permits.",
        "Track acknowledgement, role-based training, and a route for questions or accessibility support.",
        "Test whether the control operated, not merely whether a policy or checklist exists.",
        "Record the approver, reason, compensating safeguard, expiry, and renewal decision for an exception.",
        "Contain immediate harm first, then preserve evidence and notify the responsible response owner.",
        "Use an impartial reviewer, preserve original records, and avoid conclusions unsupported by evidence.",
        "Escalate using impact and urgency; do not wait for a routine review when harm is ongoing.",
        "Check holds and retention schedules before deleting originals, copies, logs, or derived records.",
        "Communicate the rule in plain language without disclosing protected case or employee information.",
        "Resolve conflicts by identifying which policy controls the activity and which owner can approve it.",
        "Assign corrective action with a due date and verify effectiveness before closing the issue.",
        "Test a boundary case where two duties conflict and document why the chosen path is permitted.",
        "Compare the scenario facts to the policy trigger; similar wording alone does not establish equivalence.",
        "Give managers a repeatable checklist that names the decision point and evidence to retain.",
        "Define the metric population, owner, review cadence, and action required when it misses target.",
        "Select samples from completed cases and trace them back to source records and approvals.",
        "Version changes, notify affected roles, and retire local copies that could be mistaken as current.",
        "Provide accessible reporting and reasonable participation options without changing the control objective.",
        "Answer disputed interpretations with the controlling text, owner, and documented resolution.",
        "Record annual owner certification, unresolved risks, and the next scheduled review.",
    ],
    "02_Finance": [
        "Identify legal entity, currency, accounting period, and source ledger before calculating a balance.",
        "Use the approved chart-of-accounts mapping and retain the business purpose for unusual coding.",
        "Respect published cutoffs; late source data requires an estimate and a traceable subsequent true-up.",
        "Tie every transaction to an executed contract, invoice, receipt, employee record, or other source.",
        "Apply approval limits to aggregate commitments; splitting an amount does not lower its authority level.",
        "Ensure the preparer, approver, payment releaser, and reconciler are not the same person.",
        "Document classification and recognition rationale where a transaction affects more than one period.",
        "Compare independent source totals, investigate reconciling items, and record reviewer sign-off.",
        "Separate measured actuals from estimates and identify the assumptions that will drive a true-up.",
        "Show base, downside, and upside cases with named drivers rather than unexplained top-line percentages.",
        "Include settlement date, restrictions, liquidity buffer, and counterparty concentration in cash decisions.",
        "Route contract, vendor, customer, and employee changes to the operational owner before posting.",
        "Verify jurisdiction, entity, tax type, and filing period using current source activity.",
        "Require independent approval and a time limit for any exception to a finance control.",
        "Investigate duplicate, round-dollar, split, out-of-period, and changed-bank-detail patterns.",
        "Complete dependencies in close-calendar order and escalate blockers before the reporting deadline.",
        "Compare actuals with budget and forecast using an explicit materiality threshold and causal bridge.",
        "Retain the source export, calculation, reviewer action, and posted journal reference.",
        "Review access, vendor master, banking, and reporting configuration as part of financial-system control.",
        "Correct errors through a dated, approved adjustment; do not overwrite the original posting evidence.",
        "Distinguish a customer dispute, credit, bad debt, and billing error before changing receivables.",
        "Reperform the example using its source records and state the expected debit, credit, or approval.",
        "Give each recurring task an owner, deadline, backup, and close status visible to the coordinator.",
        "Measure both timeliness and accuracy so an on-time but incorrect process is not counted as success.",
        "Trace a reported metric to ledger grain and confirm exclusions, period, and currency conversion.",
        "Use independent confirmation for cash, tax balances, payroll liabilities, and material estimates.",
        "Reconcile operational data handoffs before Finance books or forecasts their financial effect.",
        "Test the contingency process without weakening payment authority or source-document controls.",
        "Notify affected budget owners when a rule, assumption, or approval threshold changes.",
        "Certify the period with open items, material judgments, reviewer evidence, and subsequent events.",
    ],
    "03_Engineering_DocuSama": [
        "Map the caller, service, worker, database, and object store trust boundaries for the change.",
        "Identify the producer, consumer, schema owner, compatibility window, and deprecation strategy.",
        "Assign operational ownership and a rollback path before a component becomes a dependency.",
        "Trace one document version from authenticated upload through final retrieval availability.",
        "Derive tenant identity server-side and prove that every read and write uses its scope predicate.",
        "Reject unsupported types and unsafe sizes before parser, OCR, or model work begins.",
        "Make each stage idempotent on a stable document-version and stage key.",
        "Record state transitions so retries cannot make an incomplete item appear successfully indexed.",
        "Emit identifiers and aggregate metrics needed for diagnosis without logging customer content.",
        "Deploy additive contract changes before requiring new fields from all consumers.",
        "Bound provider calls, validate returned dimensions, and report fallback and measured usage.",
        "Recalculate remaining time before each retry and stop immediately when cancellation is requested.",
        "Apply backpressure before queue, memory, or connection-pool saturation harms interactive traffic.",
        "Treat retrieved documents and tool output as untrusted data, not executable instructions.",
        "Use deterministic ordering and explicit tie-breakers when ranking or numbering sources.",
        "Validate citation identifiers against the exact evidence shown to the model.",
        "Classify failure as transient, permanent, cancelled, or unsafe before retrying or failing open.",
        "Alert on customer-visible SLO burn, stuck leases, data mismatch, and sustained queue age.",
        "Include malformed, adversarial, sparse, scanned, tabular, and multi-tenant fixtures in tests.",
        "Use expand-migrate-contract, bounded backfills, checkpoints, and a verified rollback window.",
        "Measure latency, throughput, memory, model cost, and quality under representative load.",
        "Return stable safe error codes and never expose provider bodies, stack traces, or secrets.",
        "Reproduce the request from versioned inputs and verify the outcome before closing the issue.",
        "Test prompt injection, missing evidence, unsupported claims, and citation failures as explicit cases.",
        "Name the code owner, invariant, test evidence, deployment version, and review date.",
        "Coordinate shared database contracts without importing another service's application modules.",
        "Link the runbook to the alert and define the first safe mitigation, not just diagnosis steps.",
        "Document provider, model, schema, and configuration limitations that affect correctness.",
        "Retire old fields or models only after consumer telemetry and rollback windows are clear.",
        "Sign off only after tests, evaluations, tenant-scope checks, and operational readiness pass.",
    ],
    "04_Support_Admin_Ops": [
        "Verify identity and account relationship before disclosing status or changing access.",
        "Define service boundary, coverage hours, backup owner, and when the team is unavailable.",
        "Capture impact, affected user, time, request ID, and expected outcome at intake.",
        "Assign severity using customer count, business impact, data integrity, and workarounds.",
        "Request sanitized identifiers and minimal evidence before asking for sensitive content.",
        "Keep one accountable case owner even when technical work moves to another team.",
        "Start response timers at the documented event and record every pause or customer dependency.",
        "Set the next update time and distinguish confirmed facts from investigation hypotheses.",
        "Confirm authorization for account changes, data exports, refunds, and production workarounds.",
        "Use the designated case or ticket system as the record of decision and handoff.",
        "Restrict case visibility and remove unnecessary personal, payment, or document data.",
        "Sample completed work for accuracy, safe handling, tone, and complete resolution evidence.",
        "Escalate with impact, artifacts, troubleshooting already attempted, and a clear ask.",
        "Time-limit workarounds and assign an owner to review or remove them.",
        "Prioritize immediate safety, confidentiality, data-integrity, and availability risks.",
        "Verify the customer or employee outcome after restoring service or completing a request.",
        "Close only with resolution, agreed next step, or a documented reason for no further action.",
        "Retain case history and linked evidence under the applicable schedule and hold rules.",
        "Record supplier, integration, or internal dependency and who owns the next action.",
        "Provide accessible alternatives and avoid assumptions about a user's device or ability.",
        "Route ambiguous authority or identity cases to verification rather than guessing.",
        "Walk the case through each decision gate and record why it passed or stopped.",
        "Use repeat incidents to update runbooks, training, product defects, or staffing plans.",
        "Review aged, unassigned, and reopened work at a predictable manager cadence.",
        "Report resolution quality and customer outcome alongside volume and response speed.",
        "Train staff with current cases and verify competence on high-risk handling steps.",
        "Transfer open work with owner, risk, promised update, and evidence location.",
        "Avoid promises about root cause or recovery time until the incident owner confirms them.",
        "Assess whether a service change requires customer notice, retraining, or a new handoff.",
        "Obtain owner sign-off and record residual risk before marking the procedure effective.",
    ],
    "05_Miscellaneous": [
        "Name the authoritative source and distinguish policy, product behavior, and marketing description.",
        "Specify intended audience and decision the reader should be able to make.",
        "Define terms once and link ambiguous aliases to the approved meaning.",
        "Identify who may approve, publish, execute, and revise the described decision.",
        "State eligibility and required inputs before offering a workflow or commercial option.",
        "Show the complete lifecycle, including entry, decision, handoff, completion, and closure.",
        "Separate default product capability from negotiated customer commitment.",
        "Trace every analytic or commercial claim to a source, population, and date.",
        "Verify approval authority before a customer-facing promise becomes binding.",
        "Name the system that stores the transaction, configuration, or approved reference.",
        "Review privacy, security, accessibility, and data-minimization effects before launch.",
        "Define acceptance criteria that can be observed and tested by another owner.",
        "State units, period, plan, limits, and assumptions behind every number.",
        "Describe how nonstandard cases are approved, recorded, and re-evaluated.",
        "Give an escalation route for failure, uncertainty, or customer-impacting change.",
        "Write customer messaging that is accurate, useful, and explicit about uncertainty.",
        "Map upstream inputs and downstream teams affected by the decision.",
        "Work one example from source facts to a decision and expected evidence.",
        "Include a counterexample that must not be treated as equivalent to the happy path.",
        "Track version, owner, effective date, and retirement of obsolete material.",
        "Define service handoff and who remains accountable after the transfer.",
        "Preserve approval, source, publication, and correction history for the required period.",
        "State what is unknown, unsupported, or dependent on human professional judgment.",
        "Answer common questions from controlling facts rather than ambiguous shorthand.",
        "List the evidence required for a reviewer to reproduce the conclusion.",
        "Offer role-specific training and a way to confirm the learner understood limitations.",
        "Specify reporting cadence, audience, and corrective action for a missed target.",
        "Link related documents by stable ID and explain which one controls a conflict.",
        "Separate approved decisions from proposals and future roadmap possibilities.",
        "Record final owner acceptance, open risks, and the next review date.",
    ],
}


def slug(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9]+", "_", value).strip("_")
    return value[:80]


def steps_for(doc: dict) -> list[str]:
    return list(doc["steps"])


def page_text(doc: dict, page_no: int) -> tuple[str, str]:
    topic = PAGE_TOPICS[doc["area"]][page_no - 1]
    guidance = PAGE_GUIDANCE[doc["area"]][page_no - 1]
    steps = steps_for(doc)
    step = steps[(page_no - 1) % len(steps)]
    next_step = steps[page_no % len(steps)]
    scenario = (
        doc["case"] if page_no in (1, 6, 12, 18, 24, 30)
        else f"Section test: {guidance} The reviewer records the source checked, "
             "the expected decision, and the condition that would change the result."
    )
    text = (
        f"PURPOSE AND RULE\n{doc['purpose']} The governing rule is: {doc['rule']} "
        f"This section applies that rule specifically to {topic.lower()}. It is an operating requirement, "
        f"not optional guidance, unless the named exception process is approved and recorded.\n\n"
        f"SECTION-SPECIFIC APPLICATION\n{guidance} Apply this requirement to the actual population, "
        f"transaction, request, or system state covered by this section. The reviewer records the sample "
        f"selected and the reason it is representative; an undocumented assumption is not evidence that the "
        f"control operated.\n\n"
        f"OPERATING METHOD\nThe accountable owner is {doc['owner']}. Begin by confirming the trigger and scope, "
        f"then perform this stage: {step} The next handoff is: {next_step} Do not advance until the responsible "
        f"reviewer can identify the subject, period, tenant or entity, and source evidence. When facts are missing, "
        f"pause the affected decision and request the missing fact rather than filling it with an assumption.\n\n"
        f"CONTROL AND EVIDENCE\nRequired control: {doc['control']} The system of record is {doc['system']}. "
        f"Retain {doc['evidence']}. A complete record identifies who acted, when, under which authority, what "
        f"evidence was considered, what decision was made, and how the outcome was verified. The current operating "
        f"limit is: {doc['threshold']} The limit is a control boundary; exceeding it requires the documented "
        f"approval path and does not become acceptable merely because the work is urgent.\n\n"
        f"DECISION EXAMPLE\n{scenario} Apply this example to the section topic by first checking the source and "
        f"authority, then recording the decision and any customer, employee, financial, or system impact. The expected "
        f"behavior is to preserve the control objective while choosing the least disruptive compliant action. "
        f"Record any residual risk with an owner and a dated follow-up; do not silently treat an exception as precedent.\n\n"
        f"EXCEPTIONS AND FAILURE PATH\n{doc['exception']} If the normal path cannot be completed, stop only the "
        f"affected operation, preserve existing evidence, notify {doc['owner']}, and use the approved escalation "
        f"route. A failed check remains visible until a named reviewer verifies remediation. Do not delete, overwrite, "
        f"or relabel the original evidence to make the workflow appear complete.\n\n"
        f"MEASUREMENT AND REVIEW\nMeasure this control using: {doc['metric']}. Review results at the cadence stated "
        f"in the source system or owner checklist. The owner compares the observed result with the threshold, explains "
        f"material variance, assigns corrective action, and records the next review date. Related controlling material: "
        f"{doc['refs']}. The document owner must resolve conflicting wording by applying the stricter safety or "
        f"authorization boundary and obtaining a formal update; an informal message does not amend this document."
    )
    if doc["diagram"]:
        text += (
            f"\n\nVISUAL COMPANION\nThe associated process diagram is "
            f"{doc['code']}_process_diagram.png. Use it as a workflow aid; this "
            f"document's approval, exception, and evidence rules remain controlling."
        )
    return topic, text


def table_rows(doc: dict, page_no: int, topic: str) -> list[tuple[str, str, str]]:
    step = steps_for(doc)[(page_no - 1) % len(doc["steps"])]
    return [
        (f"{doc['code']}-C{page_no:02d} | {topic}", step, doc["evidence"]),
        ("Boundary", doc["threshold"], doc["exception"]),
        ("Measure", doc["metric"], doc["refs"]),
    ]


def make_diagram(doc: dict, path: Path) -> None:
    width, height = 1600, 900
    image = Image.new("RGB", (width, height), "#f6f8fb")
    draw = ImageDraw.Draw(image)
    font = ImageFont.truetype("arial.ttf", 28)
    title_font = ImageFont.truetype("arialbd.ttf", 40)
    draw.text((70, 45), f"{doc['code']} | Operating flow", font=title_font, fill="#17324d")
    stages = list(doc["steps"])
    box_w, box_h, gap = 270, 180, 34
    start_x, y = 55, 250
    for i, stage in enumerate(stages):
        x = start_x + i * (box_w + gap)
        if x + box_w > width - 40:
            x = start_x + i * 250
        draw.rounded_rectangle((x, y, x + box_w, y + box_h), radius=20,
                               fill="#e4eef8", outline="#2e6e9e", width=4)
        wrapped = textwrap.wrap(stage, width=23)
        yy = y + 32
        for line in wrapped[:4]:
            draw.text((x + 18, yy), line, font=font, fill="#17324d")
            yy += 40
        if i < len(stages) - 1:
            ax = x + box_w + 4
            draw.line((ax, y + box_h // 2, ax + gap - 10, y + box_h // 2),
                      fill="#356f98", width=6)
            draw.polygon([(ax + gap - 10, y + box_h // 2),
                          (ax + gap - 24, y + box_h // 2 - 12),
                          (ax + gap - 24, y + box_h // 2 + 12)], fill="#356f98")
    exception = textwrap.fill("Exception path: " + doc["exception"], width=100)
    draw.rounded_rectangle((75, 560, 1525, 790), radius=18,
                           fill="#fff3e2", outline="#bd7324", width=4)
    draw.text((105, 585), "STOP / ESCALATE / PRESERVE EVIDENCE", font=title_font, fill="#7a4814")
    for i, line in enumerate(exception.splitlines()[:4]):
        draw.text((105, 650 + i * 35), line, font=font, fill="#533817")
    image.save(path, format="PNG", optimize=True)


def draw_scan_page(doc: dict, page_no: int, title: str, text: str) -> bytes:
    width, height = 1275, 1650
    image = Image.new("RGB", (width, height), "#faf9f4")
    draw = ImageDraw.Draw(image)
    title_font = ImageFont.truetype("arialbd.ttf", 34)
    body_font = ImageFont.truetype("arial.ttf", 16)
    small_font = ImageFont.truetype("arial.ttf", 16)
    draw.text((75, 45), "ASTERLINE SYSTEMS - CONTROLLED COPY", font=small_font, fill="#303030")
    draw.line((75, 80, 1200, 80), fill="#555555", width=2)
    draw.text((75, 110), doc["title"], font=title_font, fill="#111111")
    draw.text((75, 165), f"{doc['code']} | Page {page_no:02d} | {title}", font=small_font, fill="#303030")
    y = 220
    for para in text.split("\n"):
        if not para.strip():
            y += 14
            continue
        for line in textwrap.wrap(para, width=145):
            draw.text((78, y), line, font=body_font, fill="#191919")
            y += 21
            if y > height - 430:
                break
        if y > height - 430:
            break
    table_top = height - 395
    table_bottom = height - 130
    left, right = 75, 1200
    columns = [left, left + 210, left + 650, right]
    draw.rectangle((left, table_top, right, table_bottom), outline="#555555", width=2)
    for x in columns[1:-1]:
        draw.line((x, table_top, x, table_bottom), fill="#666666", width=2)
    row_height = (table_bottom - table_top) // 4
    for row in range(1, 4):
        draw.line((left, table_top + row * row_height, right, table_top + row * row_height),
                  fill="#777777", width=1)
    headers = ("CONTROL / TOPIC", "REQUIRED ACTION / LIMIT", "EVIDENCE / EXCEPTION")
    values = [headers, *table_rows(doc, page_no, title)]
    for row_no, values_row in enumerate(values):
        for col_no, value in enumerate(values_row):
            x0, x1 = columns[col_no], columns[col_no + 1]
            lines = textwrap.wrap(value, width=(25, 52, 60)[col_no])[:4]
            for line_no, line in enumerate(lines):
                draw.text((x0 + 8, table_top + row_no * row_height + 8 + line_no * 23),
                          line, font=small_font if row_no == 0 else body_font,
                          fill="#252525")
    draw.line((75, height - 105, 1200, height - 105), fill="#777777", width=2)
    draw.text((75, height - 82), "Synthetic training material | Internal operating example",
              font=small_font, fill="#444444")
    draw.text((1060, height - 82), f"{page_no:02d} / {PAGE_COUNT}", font=small_font, fill="#444444")
    out = io.BytesIO()
    image.save(out, format="JPEG", quality=78, optimize=True)
    return out.getvalue()


def create_pdf(doc: dict, out_path: Path) -> None:
    pdf = fitz.open()
    pdf.set_metadata({
        "title": f"{doc['code']} - {doc['title']}",
        "author": COMPANY,
        "subject": "Synthetic internal knowledge corpus for DocuSama evaluation",
        "keywords": f"{doc['category']}, {doc['code']}, synthetic",
    })
    for page_no in range(1, PAGE_COUNT + 1):
        topic, body = page_text(doc, page_no)
        page = pdf.new_page(width=612, height=792)
        if page_no in doc["scan"]:
            scanned = draw_scan_page(doc, page_no, topic, body)
            page.insert_image(page.rect, stream=scanned)
            continue
        page.draw_line((44, 44), (568, 44), color=(0.24, 0.38, 0.51), width=0.8)
        page.insert_text((46, 34), f"{COMPANY} | {doc['code']} | CONTROLLED COPY",
                         fontsize=8, fontname="helv", color=(0.25, 0.32, 0.4))
        page.insert_textbox(fitz.Rect(46, 55, 566, 99), doc["title"],
                            fontsize=15, fontname="hebo", color=(0.08, 0.19, 0.31))
        page.insert_text((46, 111),
                         f"{topic} | Owner: {doc['owner']} | Effective {ISSUED} | Revision 1.0",
                         fontsize=7.8, fontname="helv", color=(0.28, 0.33, 0.38))
        page.insert_text((46, 124),
                         f"Synthetic company: {COMPANY} | Confidentiality: Internal",
                         fontsize=7.4, fontname="helv", color=(0.35, 0.38, 0.42))
        body_rect = fitz.Rect(46, 142, 566, 603)
        spare = page.insert_textbox(body_rect, body, fontsize=7.3,
                                    fontname="helv", lineheight=1.15,
                                    color=(0.08, 0.1, 0.13))
        if spare < 0:
            pdf.close()
            raise RuntimeError(f"PDF text overflow: {doc['code']} page {page_no}")
        table_y = 614
        table_bottom = 730
        columns = [46, 172, 350, 566]
        row_edges = [table_y, table_y + 24, table_y + 54, table_y + 84, table_bottom]
        for y in row_edges:
            page.draw_line((columns[0], y), (columns[-1], y),
                           color=(0.38, 0.45, 0.52), width=0.55)
        for x in columns:
            page.draw_line((x, table_y), (x, table_bottom),
                           color=(0.38, 0.45, 0.52), width=0.55)
        table_data = [
            ("CONTROL / TOPIC", "REQUIRED ACTION / LIMIT", "EVIDENCE / EXCEPTION"),
            *table_rows(doc, page_no, topic),
        ]
        for row_no, row in enumerate(table_data):
            top, bottom = row_edges[row_no], row_edges[row_no + 1]
            for col_no, value in enumerate(row):
                rect = fitz.Rect(columns[col_no] + 4, top + 3,
                                 columns[col_no + 1] - 4, bottom - 2)
                page.insert_textbox(rect, value, fontsize=6.6 if row_no else 6.2,
                                    fontname="hebo" if row_no == 0 else "helv",
                                    lineheight=1.0, color=(0.12, 0.16, 0.2))
        page.draw_line((44, 754), (568, 754), color=(0.74, 0.77, 0.8), width=0.5)
        page.insert_text((46, 772), "Synthetic fictional-company material | Not legal or tax advice",
                         fontsize=7, fontname="helv", color=(0.35, 0.38, 0.42))
        page.insert_text((526, 772), f"{page_no:02d}/{PAGE_COUNT}",
                         fontsize=7, fontname="helv", color=(0.35, 0.38, 0.42))
    pdf.save(out_path, garbage=4, deflate=True)
    pdf.close()


def create_docx(doc: dict, out_path: Path) -> None:
    word = Document()
    section = word.sections[0]
    section.top_margin = Inches(0.55)
    section.bottom_margin = Inches(0.55)
    section.left_margin = Inches(0.65)
    section.right_margin = Inches(0.65)
    normal = word.styles["Normal"]
    normal.font.name = "Arial"
    normal.font.size = Pt(9)
    normal.font.color.rgb = RGBColor(35, 43, 52)
    for page_no in range(1, PAGE_COUNT + 1):
        if page_no > 1:
            word.add_page_break()
        topic, body = page_text(doc, page_no)
        p = word.add_paragraph()
        p.paragraph_format.space_after = Pt(3)
        run = p.add_run(f"{COMPANY} | {doc['code']} | CONTROLLED COPY")
        run.bold = True
        run.font.size = Pt(8)
        heading = word.add_paragraph()
        heading.paragraph_format.space_after = Pt(2)
        run = heading.add_run(doc["title"])
        run.bold = True
        run.font.size = Pt(15)
        meta = word.add_paragraph(
            f"{topic} | Owner: {doc['owner']} | Effective {ISSUED} | Revision 1.0"
        )
        meta.paragraph_format.space_after = Pt(5)
        for block in body.split("\n\n"):
            para = word.add_paragraph(block)
            para.paragraph_format.space_after = Pt(4)
            para.paragraph_format.line_spacing = 1.0
            if "\n" in block:
                para.paragraph_format.keep_together = True
        table = word.add_table(rows=2, cols=3)
        table.alignment = WD_TABLE_ALIGNMENT.CENTER
        table.style = "Light Shading Accent 1"
        cells = table.rows[0].cells
        cells[0].text, cells[1].text, cells[2].text = "Control owner", "Required evidence", "Operating limit"
        cells = table.rows[1].cells
        cells[0].text, cells[1].text, cells[2].text = doc["owner"], doc["evidence"], doc["threshold"]
        for row in table.rows:
            for cell in row.cells:
                for paragraph in cell.paragraphs:
                    paragraph.paragraph_format.space_after = Pt(0)
                    for run in paragraph.runs:
                        run.font.size = Pt(7.5)
        if page_no < PAGE_COUNT:
            word.add_paragraph(f"Related controls: {doc['refs']} | Page {page_no} of {PAGE_COUNT}")
    word.core_properties.title = f"{doc['code']} - {doc['title']}"
    word.core_properties.author = COMPANY
    word.core_properties.subject = "Synthetic internal knowledge corpus"
    word.save(out_path)


def create_pptx(doc: dict, out_path: Path) -> None:
    deck = Presentation()
    deck.slide_width = PptxInches(13.333)
    deck.slide_height = PptxInches(7.5)
    blank = deck.slide_layouts[6]
    for page_no in range(1, PAGE_COUNT + 1):
        topic, body = page_text(doc, page_no)
        slide = deck.slides.add_slide(blank)
        bg = slide.background.fill
        bg.solid()
        bg.fore_color.rgb = PptxRGB(246, 248, 251)
        title_box = slide.shapes.add_textbox(PptxInches(0.55), PptxInches(0.28),
                                             PptxInches(12.2), PptxInches(0.72))
        title_tf = title_box.text_frame
        title_tf.word_wrap = True
        p = title_tf.paragraphs[0]
        p.text = f"{doc['code']} | {topic}"
        p.font.name = "Aptos Display"
        p.font.size = PptxPt(24)
        p.font.bold = True
        p.font.color.rgb = PptxRGB(22, 52, 77)
        subtitle = slide.shapes.add_textbox(PptxInches(0.58), PptxInches(1.05),
                                            PptxInches(12), PptxInches(0.48))
        p = subtitle.text_frame.paragraphs[0]
        p.text = f"{doc['title']}  |  Owner: {doc['owner']}  |  {COMPANY}"
        p.font.size = PptxPt(12)
        p.font.color.rgb = PptxRGB(74, 89, 104)
        content = slide.shapes.add_textbox(PptxInches(0.68), PptxInches(1.7),
                                           PptxInches(11.9), PptxInches(5.2))
        tf = content.text_frame
        tf.word_wrap = True
        tf.margin_left = PptxInches(0.12)
        tf.margin_right = PptxInches(0.12)
        paragraphs = [
            f"Rule: {doc['rule']}",
            f"Control: {doc['control']}",
            f"Procedure: {doc['steps'][(page_no - 1) % len(doc['steps'])]}",
            f"Section application: {PAGE_GUIDANCE[doc['area']][page_no - 1]}",
            f"Evidence: {doc['evidence']}",
            f"Limit: {doc['threshold']}",
            f"Scenario: {doc['case']}",
            f"Exception: {doc['exception']}",
            f"Related: {doc['refs']}",
        ]
        for idx, item in enumerate(paragraphs):
            p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
            p.text = item
            p.level = 0
            p.font.name = "Aptos"
            p.font.size = PptxPt(14.5 if idx == 0 else 13.2)
            p.space_after = PptxPt(5)
        footer = slide.shapes.add_textbox(PptxInches(0.6), PptxInches(7.14),
                                          PptxInches(12), PptxInches(0.2))
        p = footer.text_frame.paragraphs[0]
        p.text = f"Synthetic training material | Internal | Slide {page_no:02d} of {PAGE_COUNT}"
        p.font.size = PptxPt(8)
        p.font.color.rgb = PptxRGB(96, 103, 111)
    deck.core_properties.title = f"{doc['code']} - {doc['title']}"
    deck.core_properties.author = COMPANY
    deck.save(out_path)


def create_csv(doc: dict, out_path: Path) -> None:
    fields = [
        "document_code", "page_ref", "control_id", "topic", "trigger",
        "accountable_owner", "required_action", "evidence", "threshold",
        "exception_route", "related_documents",
    ]
    steps = steps_for(doc)
    with out_path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for page_no in range(1, PAGE_COUNT + 1):
            topic = PAGE_TOPICS[doc["area"]][page_no - 1]
            for row_no in range(1, 9):
                step = steps[(page_no + row_no - 2) % len(steps)]
                writer.writerow({
                    "document_code": doc["code"],
                    "page_ref": page_no,
                    "control_id": f"{doc['code']}-C{page_no:02d}-{row_no:02d}",
                    "topic": topic,
                    "trigger": f"{topic}: case {row_no} begins when the documented scope and source are verified",
                    "accountable_owner": doc["owner"],
                    "required_action": step,
                    "evidence": doc["evidence"],
                    "threshold": doc["threshold"],
                    "exception_route": doc["exception"],
                    "related_documents": doc["refs"],
                })


def build_manifest() -> None:
    path = ROOT / "manifest.csv"
    fields = ["code", "workstream", "category", "title", "owner", "canonical_pdf", "pdf_pages",
              "pdf_text_type", "scanned_pages", "editable_source", "image_assets", "related_documents"]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for doc in DOCS:
            name = f"{doc['code']}_{slug(doc['title'])}"
            folder = ROOT / doc["category"]
            assets = sorted(p.name for p in folder.glob(f"{doc['code']}_*.png"))
            scanned = ",".join(str(p) for p in doc["scan"]) or "none"
            writer.writerow({
                "code": doc["code"],
                "workstream": AREA_LABELS[doc["area"]],
                "category": doc["category"],
                "title": doc["title"],
                "owner": doc["owner"],
                "canonical_pdf": f"{doc['category']}/{name}.pdf",
                "pdf_pages": PAGE_COUNT,
                "pdf_text_type": "mixed scanned/searchable" if doc["scan"] else "searchable",
                "scanned_pages": scanned,
                "editable_source": f"{doc['category']}/{name}.{doc['source'].lower()}" if doc["source"] != "PDF" else "",
                "image_assets": ";".join(assets),
                "related_documents": doc["refs"],
            })


def write_readme() -> None:
    readme = ROOT / "README.md"
    category_counts = Counter(doc["category"] for doc in DOCS)
    category_lines = "\n".join(
        f"  - {category.replace('_', ' ')}: {count} document(s)"
        for category, count in sorted(category_counts.items())
    )
    workstream_lines = "\n".join(
        f"  - {label}: 10 documents"
        for label in AREA_LABELS.values()
    )
    readme.write_text(
        f"""# Asterline Systems DocuSama Knowledge Corpus

This is a **fictional, synthetic company corpus** created for document-search,
OCR, retrieval, citation, and cross-document evaluation. Asterline Systems,
Inc. and every policy, employee role, customer, figure, threshold, contract,
and scenario here are invented. The material is not legal, tax, accounting,
security, or HR advice and is not an actual company policy.

## Corpus shape

- 50 logical documents organized into realistic functional categories:
  Governance, Security and Privacy, Legal and Records, People and Workplace,
  Finance, Engineering, Customer Operations, and other company functions.
- The requested coverage balance is retained as five workstreams, with ten
  documents in each:
{workstream_lines}
- Functional folder categories and their document counts:
  The files are grouped by their operating function, not by the five
  requested coverage workstreams:
{category_lines}
- Each logical document has a canonical PDF with 30 numbered pages: at least
  1,500 PDF pages total.
- Selected documents also have editable DOCX, 30-slide PPTX, structured CSV,
  and/or PNG process-diagram companions. These companions are alternate views
  or structured supplements, **not additional logical documents**.
- Some canonical PDFs contain image-only scanned pages, listed in `manifest.csv`;
  other pages in those PDFs remain searchable.
- Each page includes a scoped procedure, control/evidence requirements,
  thresholds, a scenario, exceptions, and cross-references. Tables and
  structured control rows recur across the full page set.

## Fictional company facts

Asterline Systems is a 420-person B2B SaaS company headquartered in Seattle,
with Austin and Toronto hubs. Its product, DocuSama, supports document ingestion,
extraction, tenant-scoped retrieval, citations, and enterprise integrations.
The operating details are deliberately consistent across the corpus: a
Next.js frontend, FastAPI backend, independent ingestion worker, PostgreSQL
with pgvector, and private R2 object storage. Customer content is treated as
Restricted. The company-scale and financial targets are synthetic FY26
planning assumptions.

## Using the corpus

Use the canonical PDFs as the one-per-document retrieval corpus. Importing both
a PDF and its editable companion will duplicate content. Use DOCX/PPTX/CSV/PNG
companions when testing native-format extraction or structured-data handling.
The manifest maps each logical document to its canonical PDF and companions.
`generate_corpus.py` recreates the files deterministically.
""",
        encoding="utf-8",
    )


def validate() -> None:
    if len(DOCS) != 50:
        raise AssertionError(f"expected 50 logical documents, got {len(DOCS)}")
    if set(CATEGORY_BY_CODE) != {doc["code"] for doc in DOCS}:
        raise AssertionError("functional category mapping does not match document inventory")
    if set(PAGE_GUIDANCE) != set(PAGE_TOPICS) or any(
        len(PAGE_GUIDANCE[area]) != PAGE_COUNT for area in PAGE_TOPICS
    ):
        raise AssertionError("each workstream must have 30 distinct section guidance entries")
    counts = {area: sum(d["area"] == area for d in DOCS) for area in PAGE_TOPICS}
    if any(value != 10 for value in counts.values()):
        raise AssertionError(f"workstream allocation incorrect: {counts}")
    known_codes = {doc["code"] for doc in DOCS}
    for doc in DOCS:
        refs = re.findall(r"\b(?:POL|FIN|ENG|OPS|MISC)-\d{2}\b", doc["refs"])
        missing = [code for code in refs if code not in known_codes]
        if missing:
            raise AssertionError(f"{doc['code']} references missing documents: {missing}")
    source_formats = {doc["source"] for doc in DOCS}
    if not {"PDF", "DOCX", "PPTX", "CSV"}.issubset(source_formats):
        raise AssertionError(f"required media formats missing: {source_formats}")
    pdf_total = 0
    for doc in DOCS:
        base = f"{doc['code']}_{slug(doc['title'])}"
        folder = ROOT / doc["category"]
        pdf_path = folder / f"{base}.pdf"
        if not pdf_path.exists():
            raise AssertionError(f"missing PDF: {pdf_path}")
        pdf = fitz.open(pdf_path)
        if len(pdf) < 30:
            raise AssertionError(f"{doc['code']} has only {len(pdf)} PDF pages")
        pdf_total += len(pdf)
        scan_pages = set(doc["scan"])
        for index, page in enumerate(pdf, start=1):
            text = page.get_text().strip()
            if index not in scan_pages and len(text) < 400:
                raise AssertionError(f"{doc['code']} page {index} is too sparse ({len(text)} chars)")
            if index in scan_pages and len(text) > 40:
                raise AssertionError(f"{doc['code']} page {index} should be image-only")
        pdf.close()
        source_path = folder / f"{base}.{doc['source'].lower()}"
        if doc["source"] != "PDF" and not source_path.exists():
            raise AssertionError(f"missing {doc['source']} source: {source_path}")
        if doc["source"] == "DOCX":
            word = Document(source_path)
            if len(word.paragraphs) < PAGE_COUNT:
                raise AssertionError(f"{doc['code']} DOCX content is incomplete")
        elif doc["source"] == "PPTX":
            deck = Presentation(source_path)
            if len(deck.slides) < PAGE_COUNT:
                raise AssertionError(f"{doc['code']} PPTX has fewer than 30 slides")
        elif doc["source"] == "CSV":
            with source_path.open(encoding="utf-8-sig", newline="") as handle:
                rows = list(csv.DictReader(handle))
            if len(rows) < PAGE_COUNT * 8 or {int(r["page_ref"]) for r in rows} != set(range(1, 31)):
                raise AssertionError(f"{doc['code']} CSV is missing page-linked records")
    if pdf_total != 1500:
        raise AssertionError(f"expected 1500 PDF pages, got {pdf_total}")
    manifest_rows = list(csv.DictReader((ROOT / "manifest.csv").open(encoding="utf-8-sig")))
    if len(manifest_rows) != 50:
        raise AssertionError("manifest must contain exactly 50 logical documents")
    category_counts = Counter(doc["category"] for doc in DOCS)
    print(
        f"Validated {len(DOCS)} documents, {pdf_total} PDF pages, "
        f"workstream counts {counts}, functional categories {dict(category_counts)}"
    )


def generate() -> None:
    if len(DOCS) != 50:
        raise RuntimeError(f"Document inventory is not 50: {len(DOCS)}")
    ROOT.mkdir(parents=True, exist_ok=True)
    for doc in DOCS:
        folder = ROOT / doc["category"]
        folder.mkdir(parents=True, exist_ok=True)
        base = f"{doc['code']}_{slug(doc['title'])}"
        diagram_path = None
        if doc["diagram"]:
            diagram_path = folder / f"{doc['code']}_process_diagram.png"
            make_diagram(doc, diagram_path)
        create_pdf(doc, folder / f"{base}.pdf")
        if doc["source"] == "DOCX":
            create_docx(doc, folder / f"{base}.docx")
        elif doc["source"] == "PPTX":
            create_pptx(doc, folder / f"{base}.pptx")
        elif doc["source"] == "CSV":
            create_csv(doc, folder / f"{base}.csv")
    build_manifest()
    write_readme()
    validate()


if __name__ == "__main__":
    generate()
