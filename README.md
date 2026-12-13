# Sonar

**Pulse sends out a market. Sonar listens for the false echoes.**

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
| Order model | Gradient boosted trees (scikit-learn `HistGradientBoostingClassifier`) score each order | Trained model |
| Cases | Orders placed and withdrawn together become one case, ranked by the best order score | Plain code |
| Confidence | Of the 100 past cases with the closest scores, how many were spoofing, with a 95% Wilson interval. The past cases come from other days, scored by a model that never saw their stock | Plain maths |
| Second reader | Only for cases the confidence cannot settle. Claude gets the computed facts, never the answer, and gives a verdict and a reason. Code checks that each number it quotes is in the facts | Claude, optional |
| Confirm or dismiss | | The analyst |

The second reader never changes a score or a rank. `predict` does not use it and needs no network.

## How it was tested
Five folds, split by instrument, so each order is scored by a model that never saw that stock. The metric is the organisers' own: average precision per day, averaged over days. 

| On 80 days, 6,188,877 orders, 6,208 spoofs | Mean over days | Weakest stock |
|---|---|---|
| Simple rule | 0.033 | 0.006 |
| Order model, stocks it never saw | 0.548 | 0.401 |

Second reader: on 24 uncertain cases from other days it was right on 10, wrong on 5 and unsure on 9 (an earlier prompt got 12, 3 and 9). Too few to prove much, which is why it only advises. On the day shown, 8 of the top 10 cases held a real spoof order.

The shipped `predict` averages this model with the neighbour model below (`build/detector/blend.py`). It scored 0.628 on the public leaderboard and 0.636 on the private test, our only submission there, where the single model scored 0.609. We picked it on that leaderboard, so treat the gain as optimistic. The table and the page use the single model.

We also tried a second model that sees the scores of neighbouring orders. On 30 days it scored 0.469 against 0.490 for the simpler model on unseen stocks, so it is not used alone, only in the blend. `python -m detector.train --campaign` runs it again.

The day shown on the page is the one with the middle score, not the best.

## Limits
- Simulated data only. It has not been tried on a real market.
- It works after the close, because it uses what happened after each order.
- The spoofs are the organisers' synthetic kind. A new kind may be missed.

## Credits
Data: Simudyne Pulse (not included here). Libraries: polars, numpy, scikit-learn, joblib. Built during the event with Claude Code (Claude Opus 5.5, Claude Fable 5.2 for the plan and demo design).
