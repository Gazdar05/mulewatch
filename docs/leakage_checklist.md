# Leakage checklist (fill in during Phase 1, day 4)
- [ ] Split is by timestamp: train < validation < test, no overlap
- [ ] Account labels derived with a rule that is documented and does not peek past the split cut-off
- [ ] Every feature uses only transactions at or before its cut-off
- [ ] Two-hop features respect the same cut-off
- [ ] No feature built from the laundering flag or pattern type of the row being scored
- [ ] Scalers/encoders/thresholds fit on train only; tuning on validation only
- [ ] Test window touched once for the final table
- [ ] GNN: neighbour sampling and message passing must only use edges with timestamps at or before each cut-off; the GNN uses the same split and labels as the baseline.
- [ ] Split is saved as row IDs per split and loaded by both the tree model and the GNN (no re-splitting in model code)
