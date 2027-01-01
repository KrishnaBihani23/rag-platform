# Bundled data

## `english_50k.txt`

The 50,000 most frequent English words, one per line, lowercase, 2–24 letters.

Used by `app/modules/ingestion/readability.py` to decide whether a line of text
extracted from a PDF reads as English — which is how reversed table headers
(`emiT traP/lluF`) and garbled extractions are detected and repaired.

**Why a file and not a package.** Extraction has to work identically in the API
image, the worker image and CI, on the first run, with no network. A dependency
that downloads a corpus on first use is a dependency that fails in exactly the
environment where a failure is hardest to see.

**Why frequency-ranked and not a full dictionary.** A complete English word list
is around 400,000 entries and contains enough obscure three-letter strings that
genuine gibberish starts scoring as readable. The top 50,000 covers ordinary
prose, the vocabulary of an Indian institute's prospectus (`intake`,
`eligibility`, `sanctioned`, `collaboration`) and little else.

**Source and licence.** Derived from
[hackerb9/gwordlist](https://github.com/hackerb9/gwordlist)
(`frequency-alpha-alldicts.txt`), itself computed from the Google Books Ngrams
corpus and released under **Creative Commons Attribution 3.0**. Taking the
highest-ranked 50,000 purely alphabetic entries is the only transformation
applied.
