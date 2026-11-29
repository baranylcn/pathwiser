"""Trainable head on frozen sentence embeddings, trained with a listwise loss.

For every (example, candidate) pair the head sees the product and the absolute difference of the message and condition embeddings, the product of
the context and condition embeddings and a few scalars, and returns one score. Training softmaxes the candidate scores of an example together
with one learned "none of them" logit (as the cross-encoder does) and weights every example, so the loss rewards ranking and abstaining at once.
The "none" logit is a training device only: at inference the validation-tuned threshold rule decides.

Unlike the tree model of ``EmbeddingPairModel`` this learner can shape the similarity itself, which makes it the natural test of whether
more diverse training data helps a scorer on frozen features. Embeddings are cached on disk by ``embed_cached``.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from pathwiser.scorers.base import context_text
from pathwiser.scorers.embedding_pair import embed_cached
from pathwiser.scorers.training import candidate_sizes, hardware, sample_examples, split_flat

MAX_K = 10


class EmbeddingHead:
    """Frozen sentence embeddings -> small MLP over pair features -> one score per candidate."""

    needs_train = True
    needs_val = False
    CHUNK = 4000

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        train_examples: int | None = 30000,
        hidden: int = 256,
        dropout: float = 0.2,
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        epochs: int = 6,
        batch_examples: int = 64,
        seed: int = 42,
        cache_dir: str | Path | None = "data/cache",
        query_prefix: str = "",
        doc_prefix: str = "",
        threads: int | None = None,
    ) -> None:
        self.model_name, self.train_examples, self.seed = model_name, train_examples, seed
        self.hidden, self.dropout, self.lr, self.weight_decay = hidden, dropout, lr, weight_decay
        self.epochs, self.batch_examples, self.threads = epochs, batch_examples, threads
        self.query_prefix, self.doc_prefix = query_prefix, doc_prefix
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.name = "st_head"
        self.params = {
            "embedding_model": model_name,
            "train_examples": train_examples,
            "hidden": hidden,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": weight_decay,
            "epochs": epochs,
            "batch_examples": batch_examples,
            "seed": seed,
            "loss": "listwise softmax over candidates and one learned none logit, weighted by example weight",
            "features": "message*cond, |message-cond|, context*cond, cos(message,cond), cos(context,cond), has_context, log(k)",
        }
        if query_prefix or doc_prefix:
            self.params.update(query_prefix=query_prefix, doc_prefix=doc_prefix)
        self.info: dict = {}
        self._st = None
        self.net = None
        self.none_logit = 0.0
        self.dim: int | None = None

    def _encoder(self):
        if self._st is None:
            from sentence_transformers import SentenceTransformer

            self._st = SentenceTransformer(self.model_name)
            self._st.eval()
        return self._st

    def _tensors(self, records: list[dict]) -> dict:
        """Embedding tables and per-example indices of ``records`` (all numpy; converted to torch by the caller)."""
        st = self._encoder()
        msgs = sorted({r["input"]["message"] for r in records})
        ctxs = sorted({t for t in (context_text(r) for r in records) if t})
        conds = sorted({c for r in records for c in r["input"]["conditions"]})
        qp, dp = self.query_prefix, self.doc_prefix
        e_msg = embed_cached(st, self.model_name, [qp + t for t in msgs], self.cache_dir)
        e_ctx = embed_cached(st, self.model_name, [qp + t for t in ctxs], self.cache_dir) if ctxs else None
        e_cond = embed_cached(st, self.model_name, [dp + t for t in conds], self.cache_dir)
        dim = e_msg.shape[1]
        if e_ctx is None:
            e_ctx = np.zeros((0, dim), np.float32)
        msg_row, ctx_row, cond_row = ({t: i for i, t in enumerate(x)} for x in (msgs, ctxs, conds))
        n = len(records)
        cond_idx = np.full((n, MAX_K), -1, np.int64)
        for i, r in enumerate(records):
            cs = r["input"]["conditions"]
            if len(cs) > MAX_K:
                raise ValueError(f"{r.get('example_id')}: {len(cs)} candidates, the head supports at most {MAX_K}")
            cond_idx[i, : len(cs)] = [cond_row[c] for c in cs]
        return {
            "e_msg": e_msg,
            "e_ctx": e_ctx,
            "e_cond": e_cond,
            "msg": np.array([msg_row[r["input"]["message"]] for r in records], np.int64),
            "ctx": np.array([ctx_row.get(context_text(r), -1) for r in records], np.int64),
            "cond": cond_idx,
            "k": candidate_sizes(records).astype(np.int64),
        }

    def _build_net(self, dim: int):
        import torch
        from torch import nn

        torch.manual_seed(self.seed)
        in_dim = 3 * dim + 4
        self.dim = dim
        return nn.Sequential(
            nn.Linear(in_dim, self.hidden),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(self.hidden, self.hidden // 2),
            nn.GELU(),
            nn.Linear(self.hidden // 2, 1),
        )

    @staticmethod
    def _features(t: dict, rows):
        """Pair features of the examples ``rows`` -> (B, MAX_K, 3*dim + 4) and the candidate mask (B, MAX_K)."""
        import torch

        m = t["e_msg"][t["msg"][rows]]  # (B, d)
        ci = t["ctx"][rows]
        c = np.where((ci >= 0)[:, None], t["e_ctx"][np.maximum(ci, 0)] if len(t["e_ctx"]) else 0.0, 0.0).astype(
            np.float32
        )
        idx = t["cond"][rows]  # (B, K)
        mask = idx >= 0
        e = t["e_cond"][np.maximum(idx, 0)]  # (B, K, d)
        m_, c_ = torch.from_numpy(m)[:, None, :], torch.from_numpy(c)[:, None, :]
        e_ = torch.from_numpy(e)
        k = torch.from_numpy(t["k"][rows].astype(np.float32))[:, None, None].expand(-1, MAX_K, 1)
        has_ctx = torch.from_numpy((ci >= 0).astype(np.float32))[:, None, None].expand(-1, MAX_K, 1)
        feats = torch.cat(
            [
                m_ * e_,
                (m_ - e_).abs(),
                c_ * e_,
                (m_ * e_).sum(-1, keepdim=True),
                (c_ * e_).sum(-1, keepdim=True),
                has_ctx,
                torch.log(k),
            ],
            dim=-1,
        )
        return feats, torch.from_numpy(mask)

    def _scores(self, t: dict, rows):
        feats, mask = self._features(t, rows)
        s = self.net(feats).squeeze(-1)
        return s.masked_fill(~mask, float("-inf")), mask

    def fit(self, train: list[dict], val: list[dict] | None = None) -> None:
        import torch

        t0 = time.perf_counter()
        if self.threads:
            torch.set_num_threads(self.threads)
        subset = sample_examples(train, self.train_examples, self.seed)
        t = self._tensors(subset)
        t_feat = time.perf_counter() - t0
        self.net = self._build_net(t["e_msg"].shape[1])
        none = torch.nn.Parameter(torch.zeros(()))
        params = list(self.net.parameters()) + [none]
        opt = torch.optim.AdamW(params, lr=self.lr, weight_decay=self.weight_decay)
        labels = np.array([r["target"]["label"] for r in subset], np.int64)
        weights = np.array([r["weight"] for r in subset], np.float32)
        weights = weights / weights.mean()
        rng = np.random.default_rng(self.seed)
        n = len(subset)
        curve = []
        for _ in range(self.epochs):
            self.net.train()
            order = rng.permutation(n)
            total = wsum = 0.0
            for start in range(0, n, self.batch_examples):
                rows = order[start : start + self.batch_examples]
                s, mask = self._scores(t, rows)
                logits = torch.cat([s, none.expand(len(rows), 1)], dim=1)  # (B, K+1): candidates then "none"
                target = torch.from_numpy(np.where(labels[rows] >= 0, labels[rows], MAX_K))
                w = torch.from_numpy(weights[rows])
                loss = (torch.nn.functional.cross_entropy(logits, target, reduction="none") * w).sum() / w.sum()
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.item() * float(w.sum())
                wsum += float(w.sum())
            curve.append(round(total / wsum, 4))
        self.net.eval()
        self.none_logit = float(none.detach())
        self.info = {
            "train_examples": n,
            "epochs": self.epochs,
            "loss_curve": curve,
            "final_loss": curve[-1],
            "none_logit": round(self.none_logit, 4),
            "feature_seconds": round(t_feat, 1),
            "train_seconds": round(time.perf_counter() - t0, 1),
            "n_features": 3 * t["e_msg"].shape[1] + 4,
            "hardware": hardware(),
        }

    def score(self, records: list[dict]) -> list[np.ndarray]:
        import torch

        if self.net is None:
            raise RuntimeError("fit() or load() must be called before score()")
        out: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(records), self.CHUNK):
                chunk = records[i : i + self.CHUNK]
                t = self._tensors(chunk)
                s, mask = self._scores(t, np.arange(len(chunk)))
                out.extend(split_flat(s[mask].numpy().astype(np.float64), candidate_sizes(chunk)))
        return out

    def save(self, directory: str | Path) -> None:
        """Write the head's weights and settings; the frozen encoder is referenced by name."""
        import torch

        if self.net is None:
            raise RuntimeError("nothing to save before fit()")
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        torch.save(self.net.state_dict(), d / "head.pt")
        (d / "head.json").write_text(
            json.dumps(
                {"params": self.params, "dim": self.dim, "none_logit": self.none_logit, "info": self.info}, indent=2
            ),
            encoding="utf-8",
        )

    def load(self, directory: str | Path) -> None:
        import torch

        d = Path(directory)
        meta = json.loads((d / "head.json").read_text(encoding="utf-8"))
        saved = meta["params"]
        self.hidden, self.dropout = int(saved["hidden"]), float(saved["dropout"])
        self.net = self._build_net(int(meta["dim"]))
        self.net.load_state_dict(torch.load(d / "head.pt", map_location="cpu", weights_only=True))
        self.net.eval()
        self.none_logit = float(meta["none_logit"])
        self.model_name = saved["embedding_model"]
        self.params, self.info = saved, meta.get("info", {})
