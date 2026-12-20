# Sequential Movie Recommender (SASRec on MovieLens-1M)

Next-movie recommendation on MovieLens-1M. I compare a popularity baseline,
matrix factorization, and a transformer-based sequential model (SASRec) written in PyTorch.

## Setup
1. Download MovieLens 1M from GroupLens and unzip it to `data/ml-1m/`.
2. `pip install -r requirements.txt`
3. In a notebook: `from recsys import *; D = load_split("random"); run_all(D, "random")`

## Evaluation
- Leave-one-out split by time: each user's last movie is the test item,
  the one before it is validation, the rest is training.
- Items with identical timestamps are shuffled randomly, because file order
  within a tie is not real viewing order.
- Models rank all movies the user has not seen. Metrics: Recall@K, NDCG@K, MRR.
- "Strict" results only count users whose test item has a different timestamp from the previous item (3,496 of 6,040 users).

## Results (test set, Recall@10)
| Model | All users | Strict |
|---|---|---|
| Popularity | 0.0373 | 0.0383 |
| Matrix factorization | 0.0849 | 0.0686 |
| SASRec | 0.3015 | 0.2177 |

## Limitations
- MovieLens timestamps are when a movie was rated, not watched, and many ratings are entered in one sitting.
- Results come from a single run with one random seed.
