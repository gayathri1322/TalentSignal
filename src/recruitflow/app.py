"""Streamlit recruiter review application with the Heritage Luxe presentation."""
from __future__ import annotations

import html
import os
from pathlib import Path

import pandas as pd
import streamlit as st

from recruitflow.data import generate_candidates, ground_truth_pairs
from recruitflow.matching import DEFAULT_THRESHOLD, predicted_pairs, score_candidate_pairs
from recruitflow.metrics import evaluate_pairs
from recruitflow.review import ReviewStore


st.set_page_config(page_title="TalentSignal | Heritage Luxe", layout="wide", initial_sidebar_state="expanded")
_theme = Path(__file__).with_name("theme.css").read_text(encoding="utf-8")
st.markdown(f"<style>{_theme}</style>", unsafe_allow_html=True)


@st.cache_data(show_spinner="Preparing the synthetic review workspace…")
def load_data(seed: int):
    candidates = generate_candidates(300, seed)
    return candidates, score_candidate_pairs(candidates), ground_truth_pairs(candidates)


def display_value(value: object) -> str:
    return "Not provided" if pd.isna(value) or not str(value).strip() else str(value)


def safe(value: object) -> str:
    return html.escape(display_value(value))


def kpi_card(label: str, value: str, foot: str, evaluation: bool = False) -> str:
    card_class = "rf-kpi-card evaluation" if evaluation else "rf-kpi-card"
    return (
        f'<div class="{card_class}"><div class="rf-kpi-label">{html.escape(label)}</div>'
        f'<div class="rf-kpi-value">{html.escape(value)}</div>'
        f'<div class="rf-kpi-foot">{html.escape(foot)}</div></div>'
    )


def candidate_card(candidate: pd.Series) -> str:
    name = safe(candidate.full_name)
    initials = "".join(part[0] for part in display_value(candidate.full_name).split()[:2]).upper()
    return f"""
    <article class="rf-candidate-card">
      <div class="rf-candidate-top">
        <div class="rf-avatar" aria-hidden="true">{html.escape(initials)}</div>
        <div><h3 class="rf-candidate-name">{name}</h3>
          <div class="rf-candidate-id">Candidate {safe(candidate.name)}</div>
        </div>
      </div>
      <div class="rf-candidate-fields">
        <div><span class="rf-field-label">Email</span><span class="rf-field-value">{safe(candidate.email)}</span></div>
        <div><span class="rf-field-label">Phone</span><span class="rf-field-value">{safe(candidate.phone)}</span></div>
        <div><span class="rf-field-label">Job role</span><span class="rf-field-value">{safe(candidate.job_title)}</span></div>
        <div><span class="rf-field-label">Location</span><span class="rf-field-value">{safe(candidate.location)}</span></div>
      </div>
      <div class="rf-skill-line"><span class="rf-field-label">Skills</span>{safe(candidate.skills)}</div>
      <div class="rf-resume"><span class="rf-field-label">Resume summary</span>{safe(candidate.resume)}</div>
    </article>
    """


def similarity_table(row: pd.Series) -> str:
    values = [("Name similarity", row["name"]), ("Email similarity", row["email"]),
              ("Phone similarity", row["phone"]), ("Resume similarity", row["resume"])]
    body = "".join(f"<td>{value:.0%}</td>" for _, value in values)
    return f"""
    <table class="rf-similarity-table" aria-label="Candidate pair similarity scores">
      <thead><tr><th>Field</th><th>Name</th><th>Email</th><th>Phone</th><th>Resume</th><th>Combined similarity</th></tr></thead>
      <tbody><tr><th scope="row">Similarity</th>{body}<td>{row.confidence:.0%}</td></tr></tbody>
    </table>
    """


candidates, all_pairs, truth = load_data(42)
candidate_ids = candidates.candidate_id.tolist()
pair_universe = {
    (candidate_ids[i], candidate_ids[j])
    for i in range(len(candidate_ids))
    for j in range(i + 1, len(candidate_ids))
}

with st.sidebar:
    st.markdown("""
    <div class="rf-sidebar-brand"><strong>TalentSignal</strong><span>Candidate Intelligence Platform</span></div>
    <nav class="rf-side-nav" aria-label="Dashboard sections">
      <a class="active" href="#review-queue">01 &nbsp; Duplicate review</a>
      <a href="#model-evaluation">02 &nbsp; Model evaluation</a>
      <a href="#dataset-snapshot">03 &nbsp; Dataset overview</a>
    </nav>
    <div class="rf-sidebar-rule"></div>
    """, unsafe_allow_html=True)
    st.markdown("### Detection settings")
    threshold = st.slider(
        "Match score threshold", min_value=0.0, max_value=1.0,
        value=DEFAULT_THRESHOLD, step=0.01, key="match_threshold",
        help="Pairs at or above this confidence are suggested for recruiter review.",
    )
    st.caption("A higher threshold surfaces fewer, stronger suggested matches.")

predicted = predicted_pairs(all_pairs, threshold)
metrics = evaluate_pairs(predicted, truth, pair_universe)

st.markdown("""
<header class="rf-masthead">
  <div><div class="rf-eyebrow">Heritage Luxe &nbsp;·&nbsp; Talent intelligence</div>
    <h1>TalentSignal</h1>
    <p class="rf-subtitle">Intelligent candidate matching and duplicate detection.</p>
  </div>
  <div class="rf-brand-mark" aria-hidden="true">T</div>
</header>
""", unsafe_allow_html=True)

st.markdown('<section id="dataset-snapshot"></section>', unsafe_allow_html=True)
st.markdown("""
<div class="rf-section-heading"><h2 class="rf-section-title">Dataset snapshot</h2>
  <p class="rf-section-note">Seeded synthetic records · fixed evaluation sample</p></div>
""", unsafe_allow_html=True)
dataset_cols = st.columns(2, gap="medium")
dataset_cols[0].markdown(kpi_card("Synthetic candidates", f"{len(candidates):,}", "Candidate records in this sample"), unsafe_allow_html=True)
dataset_cols[1].markdown(kpi_card("Candidate pairs scored", f"{len(all_pairs):,}", "Every unordered candidate pair"), unsafe_allow_html=True)

st.markdown('<section id="model-evaluation"></section>', unsafe_allow_html=True)
st.markdown("""
<div class="rf-section-heading"><h2 class="rf-section-title">Model evaluation</h2>
  <p class="rf-section-note">Thresholded predictions compared with synthetic ground truth</p></div>
""", unsafe_allow_html=True)
evaluation_cols = st.columns(3, gap="medium")
for column, key, foot in zip(
    evaluation_cols,
    ("precision", "recall", "f1"),
    ("Of suggested pairs, correct", "Of planted duplicates, found", "Balance of precision and recall"),
):
    column.markdown(kpi_card(key.title(), f"{metrics[key]:.1%}", foot, evaluation=True), unsafe_allow_html=True)
st.caption(f"Evaluation at threshold {threshold:.2f} · {metrics['true_positive']} true positives · {metrics['false_positive']} false positives · {metrics['false_negative']} false negatives · {metrics['true_negative']} true negatives")

store = ReviewStore(os.environ.get("RECRUITFLOW_DB", "data/reviews.sqlite3"))
reviews = store.get_all()
matches = all_pairs.loc[all_pairs.score >= threshold].copy()
matches["pair_key"] = matches.apply(lambda row: tuple(sorted((row.left_id, row.right_id))), axis=1)
matches["review"] = matches.pair_key.map(lambda key: reviews.get(key, {}).get("decision", "pending"))
approved_count = sum(item["decision"] == "approved" for item in reviews.values())
rejected_count = sum(item["decision"] == "rejected" for item in reviews.values())
pending_count = int((matches.review == "pending").sum())

st.markdown('<section id="review-queue"></section>', unsafe_allow_html=True)
st.markdown("""
<div class="rf-section-heading"><h2 class="rf-section-title">Recruiter review queue</h2>
  <p class="rf-section-note">Human review is required before a match is confirmed</p></div>
""", unsafe_allow_html=True)
filter_cols = st.columns([1, 1.5], gap="medium")
status = filter_cols[0].selectbox("Review status", ["All", "Pending", "Approved", "Rejected"], key="review_status")
minimum_score = filter_cols[1].slider(
    "Minimum displayed score", min_value=float(threshold), max_value=1.0,
    value=float(threshold), step=0.01, key="minimum_display_score",
    help="Hide suggested pairs below this display score.",
)
visible = matches.loc[matches.score >= minimum_score]
if status != "All":
    visible = visible.loc[visible.review == status.lower()]
st.markdown(
    f'<div class="rf-queue-summary"><span><strong>{len(visible):,}</strong> pair(s) match these filters</span>'
    f'<span><strong>{pending_count:,}</strong> pending</span><span><strong>{approved_count:,}</strong> approved</span>'
    f'<span><strong>{rejected_count:,}</strong> rejected</span></div>',
    unsafe_allow_html=True,
)

if visible.empty:
    st.markdown('<div class="rf-empty-state">No suggested pairs match these filters. Adjust the status or score range to continue.</div>', unsafe_allow_html=True)
else:
    visible = visible.sort_values("score", ascending=False)
    labels = {
        f"{row.left_name} ({row.left_id})  ↔  {row.right_name} ({row.right_id})  ·  {row.score:.0%}  ·  {row.review.title()}": row.pair_key
        for row in visible.itertuples()
    }
    selection = st.selectbox("Candidate pair", list(labels), key="candidate_pair_selection")
    pair = labels[selection]
    row = visible.loc[visible.pair_key == pair].iloc[0]
    current = reviews.get(pair, {}).get("decision", "pending")
    current_time = reviews.get(pair, {}).get("updated_at", "")
    badge_class = current if current in {"approved", "rejected"} else "pending"
    st.markdown(
        f'<div class="rf-comparison-head"><strong>Candidate comparison</strong>'
        f'<span class="rf-status {badge_class}">{current.title()}</span></div>',
        unsafe_allow_html=True,
    )
    indexed = candidates.set_index("candidate_id")
    left, right = st.columns(2, gap="medium")
    left.markdown(candidate_card(indexed.loc[pair[0]]), unsafe_allow_html=True)
    right.markdown(candidate_card(indexed.loc[pair[1]]), unsafe_allow_html=True)

    st.markdown(
        f'<div class="rf-comparison-head"><strong>Similarity evidence</strong>'
        f'<span class="rf-confidence-pill">Combined confidence &nbsp; {row.confidence:.0%}</span></div>',
        unsafe_allow_html=True,
    )
    st.markdown(similarity_table(row), unsafe_allow_html=True)
    updated = f" · Last updated {html.escape(current_time)}" if current_time else ""
    st.markdown(
        f'<div class="rf-decision-line"><span class="rf-decision-label">Current recruiter decision{updated}</span>'
        f'<span class="rf-status {badge_class}">{current.title()}</span></div>',
        unsafe_allow_html=True,
    )
    approve_col, reject_col = st.columns(2, gap="medium")
    if approve_col.button("Approve as Duplicate", type="primary", width="stretch", key="approve_pair"):
        store.save(*pair, "approved")
    if reject_col.button("Reject Match", type="secondary", width="stretch", key="reject_pair"):
        store.save(*pair, "rejected")

with st.expander("Evaluation methodology & confusion matrix", expanded=False):
    st.markdown("""
    <p class="rf-section-note">Metrics compare thresholded predictions with the planted labels over the complete pair universe.</p>
    """, unsafe_allow_html=True)
    metric_rows = []
    for title, key, class_name in (("Precision", "precision", ""), ("Recall", "recall", "secondary"), ("F1 score", "f1", "emphasis")):
        amount = metrics[key] * 100
        metric_rows.append(
            f'<div class="rf-chart-row"><span class="rf-chart-label">{title}</span>'
            f'<div class="rf-chart-track"><div class="rf-chart-fill {class_name}" style="width:{amount:.2f}%"></div></div>'
            f'<span class="rf-chart-value">{amount:.1f}%</span></div>'
        )
    st.markdown('<div class="rf-metric-chart" role="img" aria-label="Precision, recall, and F1 metrics">' + "".join(metric_rows) + '</div>', unsafe_allow_html=True)
    st.markdown(f"""
    <table class="rf-matrix" aria-label="Confusion matrix">
      <thead><tr><th></th><th colspan="2">Predicted</th></tr>
        <tr><th>Actual</th><th>Duplicate</th><th>Not duplicate</th></tr></thead>
      <tbody>
        <tr><td>Duplicate</td><td><strong>{metrics['true_positive']}</strong>True positive</td><td><strong>{metrics['false_negative']}</strong>False negative</td></tr>
        <tr><td>Not duplicate</td><td><strong>{metrics['false_positive']}</strong>False positive</td><td><strong>{metrics['true_negative']}</strong>True negative</td></tr>
      </tbody>
    </table>
    <p class="rf-definition"><strong>Precision</strong> is the share of suggested pairs that are planted duplicates.</p>
    <p class="rf-definition"><strong>Recall</strong> is the share of planted duplicates found at this threshold.</p>
    <p class="rf-definition"><strong>F1</strong> is the harmonic mean of precision and recall.</p>
    <p class="rf-definition">Recruiter decisions are stored separately; they do not change labels or model evaluation.</p>
    """, unsafe_allow_html=True)

st.markdown('<div class="rf-footer">TALENTSIGNAL &nbsp;·&nbsp; Sample dataset uses synthetic candidate records. No live ATS or CRM integration is connected.</div>', unsafe_allow_html=True)
