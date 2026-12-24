# Evaluation data

All text was written by hand for this project. Nothing was collected from users.

## router.jsonl

240 queries, 40 topics, 3 easy and 3 hard per topic. Splits are by topic (20 train, 8 validation,
12 test), so no paraphrase or near neighbour of a test query is used for training or tuning.

Labelling rule:

- **easy**: one recalled fact, one definition, one short translation or calculation, or one
  idiomatic line of code. A correct answer fits in a few sentences and there is nothing to weigh up.
- **hard**: needs at least one of: a multi-step derivation or proof, a diagnosis from symptoms, a
  choice between options under several constraints, a design or plan, or an argument that must
  handle objections.
- If in doubt: hard.

The label describes the question. It is not a measurement of what any model gets right.

## cache_pairs.jsonl

130 query pairs (50 validation, 80 test). `same` is true when one answer would correctly serve both
questions. The different pairs are deliberate near misses, by `kind`: number, negation, entity, date,
direction (A to B or B to A), antonym, attribute (same subject, different question).
