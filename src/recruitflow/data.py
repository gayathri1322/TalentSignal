"""Deterministic, entirely synthetic candidate data for the demo."""
from __future__ import annotations
import random
from typing import Any
import pandas as pd

FIRST_NAMES = ["Avery", "Jordan", "Morgan", "Taylor", "Casey", "Riley", "Quinn", "Cameron", "Skyler", "Reese", "Rowan", "Jamie", "Alex", "Drew", "Parker", "Emerson", "Sage", "Blake", "Robin", "Kendall", "Devon", "Finley", "Harper", "Logan", "Micah"]
LAST_NAMES = ["Bennett", "Carter", "Diaz", "Ellis", "Foster", "Garcia", "Hayes", "Ibrahim", "Jones", "Kim", "Lopez", "Miller", "Nguyen", "Owens", "Patel", "Quinn", "Reed", "Shah", "Turner", "Upton", "Vega", "Wong", "Xu", "Young", "Zhang"]
SKILLS = ["Python", "SQL", "project management", "machine learning", "data analysis", "React", "AWS", "communication", "product strategy", "Java", "Excel", "analytics"]
ROLES = ["Software Engineer", "Data Analyst", "Product Manager", "ML Engineer", "UX Designer", "Recruiter", "DevOps Engineer", "Business Analyst"]

def generate_candidates(count: int = 300, seed: int = 42) -> pd.DataFrame:
    """Build synthetic candidates and planted duplicate pairs.

    For the standard 300-record sample, the first 270 rows are source records
    and the last 30 are labeled variants. A small set of the source records is
    also shaped into hard negative examples (shared names/contact details or
    similar resumes), without changing cluster labels.
    """
    if count < 2:
        raise ValueError("count must be at least 2")
    rng = random.Random(seed)
    records: list[dict[str, Any]] = []
    duplicate_count = count // 10
    duplicate_start = count - duplicate_count
    for i in range(count):
        if i == duplicate_start and count >= 30:
            _apply_hard_negatives(records)
        if i >= duplicate_start:
            source = records[i - duplicate_start].copy()
            source["candidate_id"] = f"C{i + 1:04d}"
            source_id = i - duplicate_start
            source["email"] = source["email"].replace("@", f"+updated{i}@")
            variant = source_id % 6
            if variant == 0:  # same person, updated phone
                source["phone"] = source["phone"][:-1] + str((int(source["phone"][-1]) + 1) % 10)
            elif variant == 1:  # same person, updated resume
                source["resume"] = source["resume"].replace("experienced", "seasoned").replace("Led teams", "Directed teams")
            elif variant == 2:  # name spelling variant
                source["full_name"] = _typo_name(source["full_name"])
            elif variant == 3:  # name token reordering
                source["full_name"] = " ".join(reversed(source["full_name"].split()))
            elif variant == 4:  # missing email
                source["email"] = ""
            elif variant == 5:  # missing phone
                source["phone"] = None
            records.append(source)
            continue
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        skills = rng.sample(SKILLS, k=4)
        records.append({
            "candidate_id": f"C{i + 1:04d}", "cluster_id": f"G{i:04d}",
            "full_name": f"{first} {last}", "email": f"{first.lower()}.{last.lower()}{i}@example.test",
            "phone": f"+1-555-{rng.randrange(1_000_000, 9_999_999)}", "job_title": rng.choice(ROLES),
            "location": rng.choice(["Austin", "Chicago", "Denver", "New York", "Seattle", "Remote"]),
            "skills": ", ".join(skills),
            "resume": f"{first} {last} is an experienced {rng.choice(ROLES)} with skills in {', '.join(skills)}. {rng.choice(['Led teams and delivered measurable outcomes.', 'Built reliable systems and collaborated across teams.', 'Improved workflows through research and analysis.'])}",
        })
    return pd.DataFrame.from_records(records)


def _typo_name(name: str) -> str:
    """Make a deterministic one-character spelling variation in a name."""
    parts = name.split()
    if not parts:
        return name
    index = len(parts) - 1 if len(parts[-1]) >= 3 else 0
    token = parts[index]
    if len(token) < 3:
        return name
    parts[index] = token[:-1] + ("y" if token[-1].lower() != "y" else "i")
    return " ".join(parts)


def _apply_hard_negatives(records: list[dict[str, Any]]) -> None:
    """Plant realistic non-duplicate lookalikes without altering labels."""
    records[1]["full_name"] = records[0]["full_name"]
    records[1]["email"] = "separate.mailbox@different.example.test"
    records[1]["phone"] = "+1-555-000-9017"
    records[2]["email"] = records[3]["email"] = "team@northstar.example.test"
    shared_resume = "Experienced product analyst with Python, SQL, experimentation, dashboarding, stakeholder communication, and quarterly planning experience. Led cross-functional teams and improved measurable business outcomes."
    records[4]["resume"] = "Avery Chen " + shared_resume
    records[5]["resume"] = "Jordan Lee " + shared_resume.replace("quarterly planning", "annual planning").replace("business outcomes", "customer outcomes")

def ground_truth_pairs(candidates: pd.DataFrame) -> set[tuple[str, str]]:
    """Return unordered positive pairs from synthetic cluster labels."""
    pairs: set[tuple[str, str]] = set()
    for _, group in candidates.groupby("cluster_id"):
        ids = sorted(group["candidate_id"].tolist())
        for i, left in enumerate(ids):
            pairs.update((left, right) for right in ids[i + 1:])
    return pairs
