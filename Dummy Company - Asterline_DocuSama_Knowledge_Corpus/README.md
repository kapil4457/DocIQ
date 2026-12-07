# Asterline Systems DocuSama Knowledge Corpus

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
  - Company-wide policy and governance coverage: 10 documents
  - Finance department coverage: 10 documents
  - Software engineering and DocuSama coverage: 10 documents
  - Customer support, administration, and operations coverage: 10 documents
  - Other company functions and reference material: 10 documents
- Functional folder categories and their document counts:
  The files are grouped by their operating function, not by the five
  requested coverage workstreams:
  - Business Continuity and Incident Response: 3 document(s)
  - Customer Implementation and Commercial: 4 document(s)
  - Customer Support and Success: 3 document(s)
  - Data Governance and Knowledge: 2 document(s)
  - Document Intelligence and AI: 3 document(s)
  - Finance Accounting and Close: 3 document(s)
  - Financial Planning and Treasury: 2 document(s)
  - Governance Risk and Ethics: 4 document(s)
  - IT Service and Asset Management: 2 document(s)
  - Legal Records and Contracting: 2 document(s)
  - People and Workplace: 3 document(s)
  - Procure to Pay and Expense: 2 document(s)
  - Product Strategy and Market Operations: 2 document(s)
  - Product and Platform Engineering: 7 document(s)
  - Revenue Tax and Payroll: 3 document(s)
  - Security Privacy and Trust: 4 document(s)
  - Supplier Risk and Procurement: 1 document(s)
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
