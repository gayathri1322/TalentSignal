import pytest
import pandas as pd

from recruitflow.data import generate_candidates, ground_truth_pairs
from recruitflow.matching import predicted_pairs, score_candidate_pairs
from recruitflow.metrics import evaluate_pairs
from recruitflow.review import ReviewStore


@pytest.fixture(scope="module")
def full_sample():
    candidates = generate_candidates(300, seed=42)
    pairs = score_candidate_pairs(candidates)
    truth = ground_truth_pairs(candidates)
    predictions = predicted_pairs(pairs, threshold=0.62)
    return candidates, pairs, truth, predictions


def _pair(pairs, left, right):
    mask = ((pairs.left_id == left) & (pairs.right_id == right)) | ((pairs.left_id == right) & (pairs.right_id == left))
    return pairs.loc[mask].iloc[0]


def test_generator_is_deterministic_and_has_300_records():
    first = generate_candidates(300, seed=7)
    second = generate_candidates(300, seed=7)
    assert len(first) == 300
    assert first.equals(second)
    assert len(ground_truth_pairs(first)) == 30


def test_full_dataset_preserves_exactly_300_records_and_30_labels(full_sample):
    candidates, pairs, truth, _ = full_sample
    assert len(candidates) == 300
    assert len(pairs) == 44_850
    assert len(truth) == 30


def test_full_sample_metrics_use_all_44850_possible_pairs(full_sample):
    candidates, _, truth, predictions = full_sample
    ids = candidates.candidate_id.tolist()
    universe = {(ids[i], ids[j]) for i in range(len(ids)) for j in range(i + 1, len(ids))}
    metrics = evaluate_pairs(predictions, truth, universe)
    assert metrics["recall"] == 1.0
    assert metrics["true_positive"] == 30
    assert metrics["true_negative"] + metrics["false_positive"] == 44_820


def test_same_name_different_candidates_are_not_suggested(full_sample):
    candidates, _, truth, predictions = full_sample
    assert candidates.set_index("candidate_id").loc["C0001", "full_name"] == candidates.set_index("candidate_id").loc["C0002", "full_name"]
    assert ("C0001", "C0002") not in truth
    assert ("C0001", "C0002") not in predictions


def test_shared_company_email_is_weak_evidence(full_sample):
    candidates, pairs, truth, predictions = full_sample
    assert candidates.set_index("candidate_id").loc["C0003", "email"] == candidates.set_index("candidate_id").loc["C0004", "email"]
    candidate_pair = _pair(pairs, "C0003", "C0004")
    assert candidate_pair.email == 1.0
    assert ("C0003", "C0004") not in truth
    assert ("C0003", "C0004") not in predictions
    assert candidate_pair.confidence < 0.62


def test_updated_phone_is_detected_for_same_candidate(full_sample):
    candidates, pairs, truth, predictions = full_sample
    indexed = candidates.set_index("candidate_id")
    assert indexed.loc["C0001", "phone"] != indexed.loc["C0271", "phone"]
    candidate_pair = _pair(pairs, "C0001", "C0271")
    assert candidate_pair.phone >= 0.8
    assert ("C0001", "C0271") in truth & predictions


def test_updated_resume_is_detected_for_same_candidate(full_sample):
    candidates, pairs, truth, predictions = full_sample
    indexed = candidates.set_index("candidate_id")
    assert indexed.loc["C0002", "resume"] != indexed.loc["C0272", "resume"]
    candidate_pair = _pair(pairs, "C0002", "C0272")
    assert candidate_pair.resume > 0.5
    assert ("C0002", "C0272") in truth & predictions


def test_similar_resumes_do_not_create_a_duplicate_match(full_sample):
    candidates, pairs, truth, predictions = full_sample
    candidate_pair = _pair(pairs, "C0005", "C0006")
    assert candidate_pair.resume > 0.6
    assert ("C0005", "C0006") not in truth
    assert ("C0005", "C0006") not in predictions


def test_name_spelling_variation_is_detected(full_sample):
    candidates, pairs, truth, predictions = full_sample
    indexed = candidates.set_index("candidate_id")
    assert indexed.loc["C0003", "full_name"] != indexed.loc["C0273", "full_name"]
    candidate_pair = _pair(pairs, "C0003", "C0273")
    assert candidate_pair["name"] > 0.8
    assert ("C0003", "C0273") in truth & predictions


def test_reordered_name_is_detected(full_sample):
    candidates, pairs, truth, predictions = full_sample
    indexed = candidates.set_index("candidate_id")
    assert indexed.loc["C0004", "full_name"].split() == list(reversed(indexed.loc["C0274", "full_name"].split()))
    candidate_pair = _pair(pairs, "C0004", "C0274")
    assert candidate_pair["name"] == 1.0
    assert ("C0004", "C0274") in truth & predictions


def test_missing_email_or_phone_does_not_block_matching(full_sample):
    candidates, pairs, truth, predictions = full_sample
    indexed = candidates.set_index("candidate_id")
    assert indexed.loc["C0275", "email"] == ""
    assert pd.isna(indexed.loc["C0276", "phone"])
    for left, right in (("C0005", "C0275"), ("C0006", "C0276")):
        candidate_pair = _pair(pairs, left, right)
        assert candidate_pair.confidence >= 0.62
        assert (left, right) in truth & predictions


def test_pair_scoring_and_metrics_detect_planted_pairs():
    records = generate_candidates(30, seed=12)
    pairs = score_candidate_pairs(records)
    assert len(pairs) == 435
    predicted = predicted_pairs(pairs, threshold=0.62)
    metrics = evaluate_pairs(predicted, ground_truth_pairs(records))
    assert metrics["recall"] == 1.0
    assert 0 <= metrics["precision"] <= 1
    assert 0 <= metrics["f1"] <= 1
    assert metrics["true_positive"] == 3


def test_review_store_persists_and_normalizes_pair_order(tmp_path):
    path = tmp_path / "reviews.sqlite3"
    ReviewStore(path).save("C0002", "C0001", "approved")
    reopened = ReviewStore(path)
    assert reopened.get_all()[("C0001", "C0002")]["decision"] == "approved"
    reopened.save("C0001", "C0002", "rejected")
    assert ReviewStore(path).get_all()[("C0001", "C0002")]["decision"] == "rejected"
