"""Candidate normalization, pair scoring, and thresholding."""
from __future__ import annotations
import re
from difflib import SequenceMatcher
import numpy as np
import pandas as pd
try:
    from rapidfuzz.fuzz import ratio, token_sort_ratio
except ImportError:  # Allows the demo to run in restricted/offline environments.
    def ratio(left: str, right: str) -> float:
        return 100 * SequenceMatcher(None, left, right).ratio()

    def token_sort_ratio(left: str, right: str) -> float:
        return ratio(" ".join(sorted(left.split())), " ".join(sorted(right.split())))
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

DEFAULT_THRESHOLD = 0.62
WEIGHTS = {"name": 0.25, "email": 0.30, "phone": 0.20, "resume": 0.25}
SHARED_INBOXES = {"admin", "careers", "contact", "hello", "hr", "info", "jobs", "recruiting", "support", "talent", "team"}


def _value(value: object) -> str:
    """Normalize missing values and surrounding whitespace to an empty string."""
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def _digits(value: object) -> str:
    return re.sub(r"\D", "", _value(value))


def _email_parts(value: object) -> tuple[str, str]:
    email = _value(value).lower()
    if "@" not in email:
        return "", ""
    local, domain = email.rsplit("@", 1)
    # Plus-address tags commonly change during updates without identifying a
    # different mailbox.
    return local.split("+", 1)[0], domain


def _email_score(left: object, right: object) -> float:
    local_a, domain_a = _email_parts(left)
    local_b, domain_b = _email_parts(right)
    if not local_a or not local_b or not domain_a or not domain_b:
        return 0.0
    if local_a == local_b and domain_a == domain_b:
        return 1.0
    local_similarity = ratio(local_a, local_b) / 100
    domain_similarity = ratio(domain_a, domain_b) / 100
    return local_similarity if domain_a == domain_b else 0.85 * local_similarity + 0.15 * domain_similarity


def _email_reliability(value: object, email_counts: dict[str, int]) -> float:
    local, domain = _email_parts(value)
    canonical = f"{local}@{domain}" if local and domain else ""
    exact_address = _value(value).lower()
    if canonical and (email_counts.get(exact_address, 0) > 1 or local in SHARED_INBOXES):
        return 0.15
    return 1.0

def score_candidate_pairs(candidates: pd.DataFrame) -> pd.DataFrame:
    """Score all unordered pairs on name, email, phone, and resume evidence."""
    columns = ["left_id", "right_id", "left_name", "right_name", *WEIGHTS, "available_fields", "evidence_count", "score", "confidence"]
    if len(candidates) < 2:
        return pd.DataFrame(columns=columns)
    frame = candidates.reset_index(drop=True)
    resume_texts = frame["resume"].fillna("").astype(str)
    try:
        matrix = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), min_df=1).fit_transform(resume_texts)
        resume_matrix = cosine_similarity(matrix, dense_output=True)
    except ValueError:  # Empty vocabulary when every resume is blank.
        resume_matrix = np.zeros((len(frame), len(frame)))
    emails = [_email_parts(value) for value in frame["email"]]
    email_counts: dict[str, int] = {}
    for raw_email, (local, domain) in zip(frame["email"], emails):
        if local and domain:
            canonical = _value(raw_email).lower()
            email_counts[canonical] = email_counts.get(canonical, 0) + 1
    rows = []
    for i in range(len(frame)):
        left = frame.iloc[i]
        for j in range(i + 1, len(frame)):
            right = frame.iloc[j]
            name_a, name_b = _value(left.full_name), _value(right.full_name)
            email_a, email_b = _value(left.email), _value(right.email)
            phone_a, phone_b = _digits(left.phone), _digits(right.phone)
            resume_a, resume_b = _value(left.resume), _value(right.resume)
            name = token_sort_ratio(name_a, name_b) / 100 if name_a and name_b else 0.0
            email = _email_score(email_a, email_b)
            phone = ratio(phone_a[-10:], phone_b[-10:]) / 100 if phone_a and phone_b else 0.0
            resume = float(resume_matrix[i, j])
            parts = {"name": name, "email": email, "phone": phone, "resume": resume}
            available = {"name": bool(name_a), "email": bool(email_a), "phone": bool(phone_a), "resume": bool(resume_a) and bool(resume_b)}
            evidence = [key for key in WEIGHTS if available[key]]
            effective_weights = {key: WEIGHTS[key] * (_email_reliability(email_a, email_counts) if key == "email" else 1.0) for key in evidence}
            denominator = sum(effective_weights.values())
            weighted_mean = sum(parts[key] * effective_weights[key] for key in evidence) / denominator if denominator else 0.0
            # One matching field alone is weak evidence, even if it is exact.
            confidence = weighted_mean * (0.5 if len(evidence) == 1 else 1.0)
            rows.append({"left_id": left.candidate_id, "right_id": right.candidate_id,
                         "left_name": left.full_name, "right_name": right.full_name, **parts,
                         "available_fields": ", ".join(evidence), "evidence_count": len(evidence),
                         "score": float(confidence), "confidence": float(confidence)})
    return pd.DataFrame(rows, columns=columns).sort_values("score", ascending=False).reset_index(drop=True)

def predicted_pairs(pairs: pd.DataFrame, threshold: float = DEFAULT_THRESHOLD) -> set[tuple[str, str]]:
    selected = pairs.loc[pairs.score >= threshold, ["left_id", "right_id"]]
    return {tuple(sorted(row)) for row in selected.itertuples(index=False, name=None)}
