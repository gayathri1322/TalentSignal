# Technical Design

## Data and labels

The default generator emits 300 deterministic synthetic records: 270 source candidates and 30 altered copies, yielding 30 positive unordered pairs from `cluster_id`. Hard negative examples keep distinct cluster IDs. Similarity and review logic never use `cluster_id` as a feature; it is used only for evaluation.

## Similarity and confidence

Each unordered pair receives a RapidFuzz token-sort name score, normalized email score, normalized phone score, and TF-IDF/cosine resume score. The default weights are 0.25, 0.30, 0.20, and 0.25. Missing fields are excluded before weight normalization. One-field evidence is halved. Reused exact email addresses and generic inboxes receive only 15% of the normal email weight. The output includes all four field scores, available evidence, evidence count, and combined confidence. The configurable dashboard threshold selects suggestions.

## Evaluation and review

Evaluation compares predicted pairs with synthetic cluster labels over all candidate combinations (44,850 for 300 rows) and reports precision, recall, F1, and confusion counts. SQLite stores one latest decision per unordered pair using sorted candidate IDs as a composite primary key. Review outcomes do not alter model labels, metrics, or candidate records, and do not trigger record merges.

## Limitations and privacy

All data is generated locally and no external service is called. Similarity weights and the default threshold are heuristic demo values. Synthetic evaluation does not establish production performance. Pair scoring is quadratic in the number of candidates and is intended for this small demo dataset.
