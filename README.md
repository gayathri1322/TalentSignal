# TalentSignal – Candidate Intelligence Platform

**Live Demo:** [Launch TalentSignal](https://talentsignal-n4fkml5pijvtqp42oha7kr.streamlit.app/)

An intelligent candidate matching and duplicate detection platform with human-in-the-loop recruiter review.









# TalentSignal

TalentSignal is a candidate intelligence platform for intelligent candidate matching and duplicate detection. It generates exactly 300 synthetic records, scores every unordered pair, reports precision/recall/F1 against synthetic labels, and lets a recruiter approve or reject suggestions. It never uses real candidate data and does not connect to an ATS or CRM. Approval records a review decision; the application never merges candidates automatically.

## Quick start

Requires Python 3.10 or newer.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH=src streamlit run src/recruitflow/app.py
```

Run the unit suite with:

```bash
PYTHONPATH=src pytest -q
```

Set `RECRUITFLOW_DB` to choose a SQLite file path. By default, review decisions persist at `data/reviews.sqlite3` across app restarts. The latest decision for each unordered candidate pair is retained.

## Architecture

- `src/recruitflow/data.py` creates the seeded synthetic dataset and cluster-based ground truth.
- `src/recruitflow/matching.py` normalizes fields and scores all candidate pairs.
- `src/recruitflow/metrics.py` calculates pair-level evaluation metrics.
- `src/recruitflow/review.py` stores review decisions in SQLite.
- `src/recruitflow/app.py` provides the Streamlit dashboard and review controls.
- `tests/` covers generation, matching edge cases, evaluation, and SQLite persistence.
- `docs/` contains product-scope and technical notes.

## Synthetic data and labels

For the default 300 rows, 270 source records are generated and 30 variant records are added as planted duplicates. This preserves 300 candidates and 30 positive ground-truth pairs. Variants include an updated phone, revised resume, misspelled or reordered name, and missing email or phone. Hard negative examples include distinct candidates with the same name, distinct candidates sharing a company inbox, and unrelated candidates with highly similar resume text. These examples retain different cluster labels. All values, contact details, company domains, and resumes are synthetic.

## Matching algorithm

Every unordered pair receives four visible field scores:

- **Name:** RapidFuzz token-sort similarity handles token reordering and common spelling variations.
- **Email:** comparison uses local-part similarity and domain similarity separately; plus-address tags are ignored. Exact reused addresses and generic inboxes are downweighted as ambiguous evidence.
- **Phone:** formatting is removed and the final ten digits are compared, allowing punctuation changes and small number updates.
- **Resume:** scikit-learn TF-IDF vectors with word unigrams/bigrams are compared by cosine similarity.

The base weights are 25% name, 30% email, 20% phone, and 25% resume. Missing fields are omitted and the remaining field weights are renormalized; a single available field is discounted by half. Shared inbox evidence is downweighted. The resulting score is shown as **combined confidence** and compared with the dashboard threshold (default `0.62`) to create a review suggestion. Suggestions are never treated as confirmed duplicates without recruiter approval.

## Evaluation and limitations

Precision, recall, F1, and TP/FP/FN/TN are calculated over all 44,850 possible pairs using planted cluster labels. Recruiter decisions are stored separately and do not change model labels or evaluation scores. The data and labels are synthetic, and the weights and threshold are heuristic demo settings rather than a trained or production-validated model. TF-IDF similarity is sensitive to resume wording, and pairwise scoring grows quadratically; this implementation is intended for a 300-record demo, not production-scale identity resolution.
