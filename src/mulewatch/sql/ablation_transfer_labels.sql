-- Day 16 ablation only: the laundering label of each transfer in part_rows (TRAIN rows), as a target.
-- Never an input: no graph and no feature reads this result (tests/test_ablations.py).
SELECT p.row_id, l.label
FROM part_rows p
JOIN transaction_labels l USING (row_id)
ORDER BY p.row_id;
