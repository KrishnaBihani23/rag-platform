# Demo knowledge base — Demo Tech Academy

A **fictional** training institute used for demos, the playground and (from day 13)
the evaluation set. Nothing here describes a real organisation; the phone numbers,
address and email are not real.

The content is deliberately shaped to exercise the retrieval pipeline:

| File | Exercises |
|---|---|
| `prospectus.docx` (generated) | headings, tables, nested sections → heading paths |
| `fee-structure.pdf` (generated) | a ruled table → table chunks, page numbers |
| `faq.md` | markdown headings, lists, contact details |
| `site/` (5 pages) | the crawler: nav/footer boilerplate, internal links |

The DOCX and PDF are **generated** by `scripts/build_demo_files.py` rather than
committed: they are binaries nobody can review in a diff, and the script is their
source of truth.

## Loading it

```bash
make demo-load          # or ./dev.ps1 demo-load
```

The loader signs up a `demo` tenant through the real API, uploads the three files
through the real upload endpoint, and crawls `site/` through the real crawler — so
loading the demo data is itself an end-to-end exercise of the ingestion stack.
