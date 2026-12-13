# Spoofing detector and analyst desk

Simudyne track, Algosoup FDE Hackathon, 13 December 2026. Scores every order in a trading day by how likely it is to be a spoof, then shows an analyst a short ranked list of cases with a replay of the order book.

## Run it
```
uv run predict --input <folder with features/ and files.parquet> --output predictions.csv
```
Offline, CPU only. To rebuild: put the Simudyne `train/` and `public_test/` folders in `build/data/`, then run `build/run_all.sh`.

## How it works
| Step | What | Kind |
|---|---|---|
| Features | Size, distance from the best price, lifetime, fills, what the other side traded while the order rested, and who else was withdrawn at the same moment. All relative, so nothing depends on the stock | Plain code |
| Rule A | Large, withdrawn unfilled, other side traded, pulled soon after | Plain code, our baseline |
| Model B | Gradient boosted trees give each order a probability | The only model |
| Cases | Orders placed and withdrawn together become one case, ranked by the best order score | Plain code |
| Reasons | Sentences filled from feature values | Plain code |
| Confirm or dismiss | | The analyst |

No language model is used in the product. It would be slower, need a network, and could invent a number.

## How it was tested
Five folds, split by instrument, so each order is scored by a model that never saw that stock. The metric is the organisers' own: average precision per day, averaged over days. Results are in `build/out/metrics.json` after a run, with the worst instrument beside the mean. The dashboard day is the one with the middle score, not the best.

## Limits
- Simulated data only. It has not been tried on a real market.
- It works after the close, because it uses what happened after each order.
- The spoofs are the organisers' synthetic kind. A new kind may be missed.

## Credits
Data: Simudyne Pulse. Libraries: polars, numpy, scikit-learn, joblib. Built during the event with Claude Code (Claude Opus 5.5, Claude Fable 5.2 for the plan and demo design).
