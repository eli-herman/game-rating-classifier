# Game Rating Classifier

Predicts a video game's ESRB rating (Everyone, Everyone 10+, Teen, Mature) from its content descriptors.
Built for MIS 4357 with scikit-learn.

**Result: 84.2% accuracy on 500 held-out games.**

## How it works
- 1,895 training games and 500 test games
- 31 yes/no content descriptors (violence, language, blood, and so on)
- k-nearest neighbors with k = 11, distance-weighted, using **Jaccard similarity**

Every feature is true or false, so ordinary distance fits badly. Jaccard compares which flags two games share, which fits this data.

## Where it misses
79 of 500 predictions are wrong. Almost all of them are next-door ratings: Teen vs. Mature, or Teen vs. Everyone 10+.

## Run it
```bash
pip install -r requirements.txt
python game_ratings.py
```
It prints the accuracy and writes `data/game_ratings_predictions.csv`.
