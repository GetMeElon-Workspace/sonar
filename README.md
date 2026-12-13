# Sonar

**Pulse sends out a market. Sonar listens for the false echoes.**

Sonar scores every order in a trading day by how likely it is to be a spoof, groups suspicious orders into cases, and gives an analyst ten to look at. Each case comes with a replay of the order book, the evidence, and a confidence figure you can check by counting.

Built for the Simudyne track of the Algosoup FDE Hackathon, London, 13 December 2026.

| Result | Score |
|---|---|
| **Private test, 25 unseen days, one submission allowed** | **0.636**, first of four teams when last checked |
| Public test, 25 days | 0.628, against 0.791 for the organisers' baseline |
| Our own test on stocks the model never saw, 80 days, single model | 0.548, against 0.033 for a simple rule |

The score is average precision per day, averaged over days. It measures how well real spoofs rank above everything else. 1 is perfect. Random order scores about 0.001, because about 1 order in 1,000 is a spoof. It is not accuracy.

![A case in Sonar: the evidence and the decision](docs/case.jpg)

## See it

Download [`build/dashboard/index.html`](build/dashboard/index.html) and open it in a browser. It is one file and needs no server or network. Space moves forward and the arrow keys change case. It shows ten cases from one simulated day, then one spoof we missed and one rule alert that was not a spoof, which the model ranked low.

## The problem

Spoofing means placing orders you do not intend to fill, so the market looks busier on one side, then cancelling them once the price or another trade has gone your way. Honest traders cancel orders all the time, so one big cancelled order proves nothing.

Fixed rules struggle with this. On the day we show, 130 of 131,621 orders are spoofs. We let our own simple rule raise 650 alerts, five for every real spoof, and only 4 of them were spoofs.

## How we thought about it

These were our bets, and how each one turned out. We added the checkable confidence while building. The rest were written down before the detector.

| Bet | Why | What happened |
|---|---|---|
| **Look for groups, not single orders** | Spoofers layer several orders and pull them together | Partly held up. The strongest signals are about the orders placed and pulled alongside, but the model built on neighbours' scores lost on its own and only helped in the blend |
| **Use what happened afterwards** | Surveillance runs after the close, so the whole life of an order is fair evidence | Kept. The cost is that Sonar does not run live |
| **No raw sizes or prices** | They do not carry over to another stock | Kept. A bigger model that was also given absolute sizes and counts scored lower on the public test, though that run changed more than one thing |
| **Test on stocks the model never saw** | Splitting by order would let the model see the same day twice and flatter the score | Kept. It exposed LLOY as our weak spot |
| **Keep the language model out of the scoring** | Tens of thousands of orders a day, up to about 134,000, need a fast and repeatable score that a compliance officer can follow | Kept. Claude only reads unclear cases, and only advises |
| **Show a checkable confidence, not the raw score** | A model that says 0.98 is not right 98% of the time | Held up. The top case scores about 0.98, but 76 of the 100 most similar past cases were real |
| **Show our mistakes** | An analyst needs to know how the tool fails | The first case on the page is a false alarm, and we include a miss |

## How it works

| Step | What it does | Done by |
|---|---|---|
| 1. Measure | 71 measurements per order: size, distance from the best price, lifetime, fills, trades on the other side, and which orders came and went with it | Code |
| 2. Score | One set of models scores each order from its 71 measurements. A second also sees how its neighbours scored. We average the two as log odds | Trained models |
| 3. Group | Orders placed and withdrawn together become one case, ranked by its highest scoring order | Code |
| 4. Check the odds | Of the 100 past cases with the closest scores, how many were spoofing, with a 95% Wilson interval. Those cases come from other days, scored by a model that never saw their stock | Code |
| 5. Second opinion | For cases the confidence cannot settle, Claude reads the computed facts and gives a verdict with a reason. Code checks that each number it quotes appears in those facts, and flags the reason if one does not | Claude, optional |
| 6. Decide | Confirm or dismiss | The analyst |

The models are scikit-learn `HistGradientBoostingClassifier`, a form of gradient boosted trees. Each one trains on every spoof and a sample of ordinary orders. The first set then gets a second round that adds its own worst false alarms.

Claude never changes a score or a rank. `predict` does not use it and needs no network. The number check has a limit: it confirms a number appears in the facts, not that it is attached to the right one. Two of the ten reasons on the page are flagged.

**The page and the final score use different versions.** The cases, confidence figures and charts on the page use the order model alone, as scored in the unseen stock test. The 0.628 and 0.636 come from the blend.

## What we tested

### On stocks the model never saw

Five folds, one per stock, so every order is scored by a model that never saw that stock.

| Version | Days | Mean | Weakest stock | Verdict |
|---|---|---|---|---|
| Simple rule | 80 | 0.033 | 0.006 | Our starting point |
| **Order model** | 80 | **0.548** | 0.401 (LLOY) | **Kept** |
| Order model plus six new signals | 80 | 0.538 | about 0.35 (LLOY) | Rejected |
| Order model | 30 | 0.490 | 0.148 (LLOY) | Replaced by the 80 day version |
| Neighbour model alone | 30 | 0.469 | 0.020 (LLOY) | Not used alone |

More data helped most where we were weakest: LLOY went from 0.148 to 0.401. The 30 and 80 day rows are measured on different sets of days, so compare them loosely.

**These scores move with the random seed.** The order model's 0.548 is one seed. A second seed scored 0.524 on the same test, so treat differences of a few hundredths with care. The shipped version averages three seeds to steady it.

On stocks it had seen but days it had not, the order model scored 0.618.

### On the public leaderboard

| Version | Score | Verdict |
|---|---|---|
| Order model, 30 days of training | 0.572 | First entry |
| Order model, 80 days | 0.609 | Better |
| Neighbour model alone | 0.593 | Worse alone |
| **Order model and neighbour model, averaged** | **0.628** | **Our final version** |
| Bigger models with three extra size and count signals | 0.604 | Rejected |
| All four averaged | 0.617 | Rejected |

We picked the blend on this leaderboard, so its gain there is likely to be flattering. The private test was the fair check: one attempt, 0.636.

### Six signals that sounded right and did not help

The idea was that a spoof runs away when the price comes towards it, tilts the book, and is pulled after a trade on the other side.

| Share of orders | Spoofs | Lookalikes the model finds hardest |
|---|---|---|
| Pulled unfilled as the price came closer | 18% | 15% |
| Tilted the book their way | 57% | 24% |
| Pulled unfilled just after trading on the other side | 50% | 35% |

Tilt does separate the two groups, but the model already sees the book before and after each order. Here is what adding all six did:

| Test | Without | With | Days better |
|---|---|---|---|
| Unseen stocks, first seed | 0.548 | 0.538 | 37 of 80 |
| Unseen stocks, second seed | 0.524 | 0.538 | 51 of 80 |
| Known stocks, unseen days | 0.618 | 0.616 | 39 of 80 |

The two seeds disagree, so we found no reliable gain and left the signals out. More seeds would be needed to settle it. Code: [`build/experiments/flee_features.py`](build/experiments/flee_features.py).

### Is the confidence honest?

We fitted a logistic regression of the real outcome on the model's score, over 40,783 past cases from 79 days, of which 1,691 were spoofing. The line is a rough fit: too low for middling scores, and too confident at the very top, where it says 94% and the count says 76%. So the page shows the count and its range, not the line.

At the point where the order model catches about 40% of spoofs, 66% of the orders it flags are spoofs. For the simple rule at a similar point it is 0.6%.

![The regression line against what really happened](docs/result.jpg)

### Is Claude useful as a second reader?

On 24 uncertain cases from other days, where we knew the answer:

| Prompt | Right | Wrong | Unsure |
|---|---|---|---|
| First version | 12 | 3 | 9 |
| Rewritten in plainer words, used on the page | 10 | 5 | 9 |

That is too few cases to prove much. Only 9 of the 24 were spoofs, so saying "not a spoof" every time would have been right 15 times. It is why Claude advises and never decides.

## Mistakes we found and fixed

- **A misleading size figure.** One percentile made ordinary orders look extreme, so we removed it.
- **Two price levels shown as one.** Measuring from the middle of the spread caused a rounding clash. Distances now count from the best price.
- **We briefly shipped the wrong blend.** We switched to the four way average, which scored 0.617, although the two way blend had already scored 0.628. We switched back before the private submission.

**Where the true labels touch the page:** they set how many alerts the simple rule may raise, they pick which miss and which low ranked alert to show, and they supply the answers. They never decide which orders the model groups or how a case is ranked.

## What it cannot do

- **It does not run live.** It uses what happened after each order. Most signals are known soon after a cancel, so near live alerts look possible, but we have not built or tested them.
- **It has only seen simulated data.** It has not been tried on a real market.
- **It misses things.** On the day we show, 8 of the top 10 cases contain a real spoof. Two are false alarms, and one real spoof sits at rank 522 of 532: a single order that was filled, not pulled. The ten cases hold 51 of the day's 130 spoof orders. Another 21 cases with a real spoof rank below tenth, and 34 spoof orders are in no case at all.
- **It cannot prove intent.** It gives an investigator a ranked case with evidence.
- **It is behind the organisers' baseline** on the public test, 0.628 against 0.791.

## What we would do next

1. Close the gap to the baseline, starting with the stocks and spoof types we miss.
2. Try a graph model, where orders are linked by when they were placed and pulled. Adding neighbours to the blend helped, which suggests there is more to find.
3. Build a version that uses only what is known about a second after a cancel, and measure what that costs.
4. Test the second reader on hundreds of cases, not 24.

## Run it yourself

You need [uv](https://docs.astral.sh/uv/) and Python 3.12 or later.

```
uv run predict --input <folder with features/ and files.parquet> --output predictions.csv
```

The trained model is included. It runs offline on a CPU. The Simudyne dataset is not included.

To retrain, put Simudyne's `train/` and `public_test/` folders in `build/data/`, then:

```
cd build
uv run python -m detector.train              # order model and the unseen stock test
uv run python -m detector.blend              # adds the neighbour models, which gives the version we submitted
uv run python -m detector.cases              # rebuilds the page
```

Retraining replaces the included model. Add `--campaign` to the first command to measure the neighbour model on its own.

The scripts in `build/experiments/` are a record of what we ran. `flee_features.py` runs after training with `PYTHONPATH=. uv run python experiments/flee_features.py`. `bigger_model.py` relies on working files that are not included, so it will not run as it is.

| Folder | What is in it |
|---|---|
| `build/detector/` | Measurements, training, scoring, cases, second reader |
| `build/dashboard/` | The review page |
| `build/experiments/` | Ideas we tested and rejected |

## Credits

Data: Simudyne Pulse. The review page contains short order book extracts from that simulated data. Libraries: polars, numpy, scipy, scikit-learn, joblib. Built with Claude Code, using Claude Opus 5.5 and Claude Fable 5.2.
