import json, math, os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader

MAX_LEN = 200


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


# ------------------------------------------------------------------ data
class Data:
    pass


def load_split(tie_mode="random", seed=0, path="data/ml-1m/ratings.dat"):
    """Leave-one-out split by time. tie_mode: 'random' shuffles items that share a
    timestamp; 'file' keeps the original file order (what we did before)."""
    df = pd.read_csv(path, sep="::", engine="python",
                     names=["user_id", "item_id", "rating", "timestamp"])
    if tie_mode == "random":
        df["key"] = np.random.default_rng(seed).random(len(df))
    else:
        df["key"] = np.arange(len(df))
    df = df.sort_values(["user_id", "timestamp", "key"]).reset_index(drop=True)

    item2idx = {iid: i + 1 for i, iid in enumerate(sorted(df.item_id.unique()))}
    user2idx = {uid: i for i, uid in enumerate(sorted(df.user_id.unique()))}
    df["item"] = df.item_id.map(item2idx)
    df["user"] = df.user_id.map(user2idx)

    seqs = df.groupby("user")["item"].apply(list).to_dict()
    D = Data()
    D.n_users, D.n_items = len(user2idx), len(item2idx)
    D.train = {u: s[:-2] for u, s in seqs.items()}
    D.val = {u: s[-2] for u, s in seqs.items()}
    D.test = {u: s[-1] for u, s in seqs.items()}

    # users whose test item is NOT tied with the previous item (cleanest evaluation)
    prev_ts = df.groupby("user")["timestamp"].shift(1)
    last = df.assign(prev_ts=prev_ts).groupby("user").tail(1).sort_values("user")
    D.untied = torch.tensor(last["timestamp"].values != last["prev_ts"].values)
    return D


# --------------------------------------------------------------- metrics
def make_inputs(D, split):
    seen = torch.zeros(D.n_users, D.n_items + 1, dtype=torch.bool)
    for u in range(D.n_users):
        hist = D.train[u] + ([D.val[u]] if split == "test" else [])
        seen[u, hist] = True
    tgt = D.val if split == "val" else D.test
    return seen, torch.tensor([tgt[u] for u in range(D.n_users)])


def evaluate(scores, targets, seen, ks=(10, 20), users=None):
    scores = scores.clone().float()
    scores[:, 0] = float("-inf")
    scores[seen] = float("-inf")
    t = scores.gather(1, targets[:, None])
    rank = (scores > t).sum(1) + (scores == t).sum(1)   # ties counted pessimistically
    if users is not None:
        rank = rank[users]
    out = {}
    for k in ks:
        hit = (rank <= k).float()
        out[f"Recall@{k}"] = round(hit.mean().item(), 4)
        out[f"NDCG@{k}"] = round((hit / torch.log2(rank.float() + 1)).mean().item(), 4)
    out["MRR"] = round((1.0 / rank.float()).mean().item(), 4)
    return out


def popularity_scores(D):
    counts = torch.zeros(D.n_items + 1)
    for s in D.train.values():
        for i in s:
            counts[i] += 1
    return counts.expand(D.n_users, -1)


# -------------------------------------------------------- generic training
def fit(model, loader, loss_fn, score_fn, D, device, lr, wd, patience, max_epochs, ckpt=None):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=wd)
    val_seen, val_targets = make_inputs(D, "val")
    best, best_state, bad = -1, None, 0
    for epoch in range(1, max_epochs + 1):
        model.train()
        total, n = 0.0, 0
        for batch in loader:
            batch = [b.to(device) for b in batch]
            loss = loss_fn(model, *batch)
            opt.zero_grad(); loss.backward(); opt.step()
            total += loss.item(); n += 1
        r = evaluate(score_fn(model, "val"), val_targets, val_seen)
        print(f"epoch {epoch:3d} | loss {total / n:.3f} | "
              f"val Recall@10 {r['Recall@10']:.4f} NDCG@10 {r['NDCG@10']:.4f}")
        if r["Recall@10"] > best:
            best, bad = r["Recall@10"], 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            if ckpt:
                torch.save(best_state, ckpt)       # saved every time validation improves
        else:
            bad += 1
            if bad >= patience:
                print("early stop at epoch", epoch)
                break
    model.load_state_dict(best_state)
    return model


# ------------------------------------------------------------------- MF
class MF(nn.Module):
    def __init__(self, n_users, n_items, dim=64):
        super().__init__()
        self.user = nn.Embedding(n_users, dim)
        self.item = nn.Embedding(n_items + 1, dim, padding_idx=0)
        nn.init.normal_(self.user.weight, std=0.05)
        nn.init.normal_(self.item.weight, std=0.05)

    def forward(self, u):
        return self.user(u) @ self.item.weight.T


def train_mf(D, device, dim=64, ckpt=None):
    us, its = [], []
    for u in range(D.n_users):
        for i in D.train[u]:
            us.append(u); its.append(i)
    loader = DataLoader(TensorDataset(torch.tensor(us), torch.tensor(its)),
                        batch_size=1024, shuffle=True)
    model = MF(D.n_users, D.n_items, dim).to(device)

    def loss_fn(m, u, i):
        return F.cross_entropy(m(u), i)

    @torch.no_grad()
    def score_fn(m, split):
        m.eval()
        return m(torch.arange(D.n_users, device=device)).cpu()

    model = fit(model, loader, loss_fn, score_fn, D, device,
                lr=1e-3, wd=1e-5, patience=8, max_epochs=100, ckpt=ckpt)
    return model, score_fn


# --------------------------------------------------------------- SASRec
def pad_right(seq, L):
    seq = seq[-L:]
    return seq + [0] * (L - len(seq))


class SASRec(nn.Module):
    def __init__(self, n_items, d=64, heads=2, layers=2, max_len=MAX_LEN, dropout=0.2):
        super().__init__()
        self.d = d
        self.item = nn.Embedding(n_items + 1, d, padding_idx=0)
        self.pos = nn.Embedding(max_len, d)
        self.drop = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(
            d_model=d, nhead=heads, dim_feedforward=4 * d, dropout=dropout,
            activation="gelu", batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)
        self.register_buffer("causal", torch.triu(
            torch.ones(max_len, max_len, dtype=torch.bool), diagonal=1))
        nn.init.normal_(self.item.weight, std=0.02)
        nn.init.normal_(self.pos.weight, std=0.02)
        with torch.no_grad():
            self.item.weight[0].zero_()

    def forward(self, x):
        B, L = x.shape
        h = self.item(x) * math.sqrt(self.d) + self.pos(torch.arange(L, device=x.device))
        h = self.drop(h)
        h = self.enc(h, mask=self.causal[:L, :L])
        return self.norm(h)


def train_sasrec(D, device, d=64, heads=2, layers=2, max_len=MAX_LEN, dropout=0.2, ckpt=None):
    X, Y = [], []
    stride = max_len // 2
    for u in range(D.n_users):
        seq = D.train[u]
        end = len(seq)
        while end >= 2:
            w = seq[max(0, end - max_len - 1):end]
            X.append(pad_right(w[:-1], max_len))
            Y.append(pad_right(w[1:], max_len))
            end -= stride
    loader = DataLoader(TensorDataset(torch.tensor(X), torch.tensor(Y)),
                        batch_size=128, shuffle=True)
    print("training windows:", len(X))
    model = SASRec(D.n_items, d, heads, layers, max_len, dropout).to(device)

    def loss_fn(m, xb, yb):
        h = m(xb)
        mask = yb != 0
        return F.cross_entropy(h[mask] @ m.item.weight.T, yb[mask])

    @torch.no_grad()
    def score_fn(m, split):
        m.eval()
        out = []
        for s in range(0, D.n_users, 512):
            batch = range(s, min(s + 512, D.n_users))
            seqs, lens = [], []
            for u in batch:
                hist = D.train[u] + ([D.val[u]] if split == "test" else [])
                hist = hist[-max_len:]
                lens.append(len(hist))
                seqs.append(hist + [0] * (max_len - len(hist)))
            h = m(torch.tensor(seqs, device=device))
            idx = torch.arange(len(seqs), device=device)
            last = h[idx, torch.tensor(lens, device=device) - 1]
            out.append((last @ m.item.weight.T).cpu())
        return torch.cat(out)

    model = fit(model, loader, loss_fn, score_fn, D, device,
                lr=1e-3, wd=0.0, patience=10, max_epochs=100, ckpt=ckpt)
    return model, score_fn


# ----------------------------------------------------------- run everything
def run_all(D, tag, out_dir="outputs"):
    device = get_device()
    print("device:", device)
    os.makedirs(out_dir, exist_ok=True)
    test_seen, test_targets = make_inputs(D, "test")
    results = {}

    def record(name, scores):
        results[name] = {
            "all_users": evaluate(scores, test_targets, test_seen),
            "untied_test_users": evaluate(scores, test_targets, test_seen, users=D.untied),
        }
        print(name, results[name])
        with open(f"{out_dir}/results_{tag}.json", "w") as f:
            json.dump(results, f, indent=2)

    record("popularity", popularity_scores(D))
    mf, score_fn = train_mf(D, device, ckpt=f"{out_dir}/mf_{tag}.pt")
    record("matrix_factorization", score_fn(mf, "test"))
    sas, score_fn = train_sasrec(D, device, ckpt=f"{out_dir}/sasrec_{tag}.pt")
    record("sasrec", score_fn(sas, "test"))
    return results
