# Product Scope

## Purpose

Demonstrate duplicate candidate detection and a human review workflow using only synthetic records. Recruiters can compare a suggested pair, inspect field-level evidence, and persist an approve or reject decision.

## Included

- Exactly 300 reproducible synthetic candidate records with 30 planted duplicate pairs.
- Similarity signals for names, email addresses, phone numbers, and resume text.
- A configurable threshold and pair-level precision, recall, F1, and confusion counts.
- A Streamlit review queue with pending, approved, and rejected filters.
- SQLite persistence for the latest decision per unordered pair.

## Excluded

Real candidate data, production identity resolution, authentication, multi-user access control, Recruit CRM integration, and automated record merging. A recruiter decision records a review outcome; it does not merge or delete records.
