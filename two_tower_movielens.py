"""Basic two-tower recommender on MovieLens 100K.

What this example deliberately includes:
  * implicit-feedback conversion (ratings >= 4)
  * per-user chronological train/validation/test split
  * separate user and item towers
  * in-batch softmax negatives without duplicate-item false negatives
  * exact Recall@K and NDCG@K evaluation over the full item catalog

Run:
    python two_tower_movielens.py --epochs 12

Dependencies:
    pip install numpy pandas torch
"""

from __future__ import annotations

import argparse
import random
import urllib.request
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset


DATA_URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def download_movielens(data_dir: Path) -> Path:
    """Download only u.data from the public MovieLens 100K archive."""
    data_dir.mkdir(parents=True, exist_ok=True)
    ratings_path = data_dir / "u.data"
    if ratings_path.exists():
        return ratings_path

    archive_path = data_dir / "ml-100k.zip"
    print(f"Downloading {DATA_URL}")
    urllib.request.urlretrieve(DATA_URL, archive_path)
    with zipfile.ZipFile(archive_path) as archive:
        ratings_path.write_bytes(archive.read("ml-100k/u.data"))
    archive_path.unlink()
    return ratings_path


def load_and_split(data_dir: Path):
    ratings_path = download_movielens(data_dir)
    columns = ["raw_user_id", "raw_item_id", "rating", "timestamp"]
    ratings = pd.read_csv(ratings_path, sep="\t", names=columns)

    # Treat strong ratings as positive implicit-feedback events.
    positives = ratings.loc[ratings["rating"] >= 4].copy()
    counts = positives.groupby("raw_user_id").size()
    eligible_users = counts[counts >= 3].index
    positives = positives[positives["raw_user_id"].isin(eligible_users)]

    user_values = sorted(positives["raw_user_id"].unique())
    item_values = sorted(positives["raw_item_id"].unique())
    user_to_idx = {value: idx for idx, value in enumerate(user_values)}
    item_to_idx = {value: idx for idx, value in enumerate(item_values)}
    positives["user_id"] = positives["raw_user_id"].map(user_to_idx)
    positives["item_id"] = positives["raw_item_id"].map(item_to_idx)
    positives = positives.sort_values(["user_id", "timestamp"])

    # The newest event is test, the second-newest validation, and older events train.
    reverse_position = positives.groupby("user_id").cumcount(ascending=False)
    test = positives.loc[reverse_position == 0, ["user_id", "item_id"]]
    validation = positives.loc[reverse_position == 1, ["user_id", "item_id"]]
    train = positives.loc[reverse_position >= 2, ["user_id", "item_id"]]

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True),
        len(user_values),
        len(item_values),
    )


class InteractionDataset(Dataset):
    def __init__(self, frame: pd.DataFrame):
        self.users = torch.tensor(frame["user_id"].to_numpy(), dtype=torch.long)
        self.items = torch.tensor(frame["item_id"].to_numpy(), dtype=torch.long)

    def __len__(self) -> int:
        return len(self.users)

    def __getitem__(self, index: int):
        return self.users[index], self.items[index]


class Tower(nn.Module):
    def __init__(self, cardinality: int, embedding_dim: int, hidden_dim: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Embedding(cardinality, embedding_dim),
            nn.Linear(embedding_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, embedding_dim),
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.network(ids), dim=-1)


class TwoTower(nn.Module):
    def __init__(
        self,
        num_users: int,
        num_items: int,
        embedding_dim: int = 64,
        hidden_dim: int = 128,
        temperature: float = 0.07,
    ):
        super().__init__()
        self.user_tower = Tower(num_users, embedding_dim, hidden_dim)
        self.item_tower = Tower(num_items, embedding_dim, hidden_dim)
        self.temperature = temperature

    def loss(self, user_ids: torch.Tensor, positive_item_ids: torch.Tensor):
        """In-batch sampled-softmax loss using unique candidate items.

        Collapsing duplicate item IDs is important: otherwise two examples for
        the same item would incorrectly treat each other's identical item as a
        negative class.
        """
        unique_items, labels = torch.unique(
            positive_item_ids, sorted=False, return_inverse=True
        )
        user_vectors = self.user_tower(user_ids)
        item_vectors = self.item_tower(unique_items)
        logits = user_vectors @ item_vectors.T / self.temperature
        return F.cross_entropy(logits, labels)


def interaction_sets(frame: pd.DataFrame) -> dict[int, set[int]]:
    result: dict[int, set[int]] = defaultdict(set)
    for user_id, item_id in frame.itertuples(index=False):
        result[int(user_id)].add(int(item_id))
    return result


@torch.no_grad()
def evaluate(
    model: TwoTower,
    targets: pd.DataFrame,
    seen_items: dict[int, set[int]],
    num_items: int,
    k: int,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[float, float]:
    """Exact full-catalog evaluation; suitable because MovieLens is small."""
    model.eval()
    all_item_ids = torch.arange(num_items, device=device)
    item_vectors = model.item_tower(all_item_ids)

    recalls, ndcgs = [], []
    target_users = targets["user_id"].to_numpy()
    target_items = targets["item_id"].to_numpy()

    for start in range(0, len(targets), batch_size):
        users_np = target_users[start : start + batch_size]
        items_np = target_items[start : start + batch_size]
        users = torch.tensor(users_np, dtype=torch.long, device=device)
        scores = model.user_tower(users) @ item_vectors.T

        # Do not recommend items already consumed before the target event.
        for row, user_id in enumerate(users_np):
            consumed = list(seen_items.get(int(user_id), ()))
            if consumed:
                scores[row, consumed] = -torch.inf

        top_items = scores.topk(k=min(k, num_items), dim=1).indices.cpu().numpy()
        for recommended, target in zip(top_items, items_np):
            positions = np.flatnonzero(recommended == target)
            hit = len(positions) > 0
            recalls.append(float(hit))
            ndcgs.append(1.0 / np.log2(positions[0] + 2) if hit else 0.0)

    return float(np.mean(recalls)), float(np.mean(ndcgs))


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = choose_device(args.device)
    train_df, validation_df, test_df, num_users, num_items = load_and_split(
        Path(args.data_dir)
    )

    print(
        f"users={num_users:,} items={num_items:,} "
        f"train={len(train_df):,} validation={len(validation_df):,} "
        f"test={len(test_df):,} device={device}"
    )

    loader = DataLoader(
        InteractionDataset(train_df),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
    )
    model = TwoTower(
        num_users=num_users,
        num_items=num_items,
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        temperature=args.temperature,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )

    train_seen = interaction_sets(train_df)
    best_recall = -1.0
    best_state = None

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_examples = 0
        for user_ids, item_ids in loader:
            user_ids, item_ids = user_ids.to(device), item_ids.to(device)
            optimizer.zero_grad()
            loss = model.loss(user_ids, item_ids)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(user_ids)
            total_examples += len(user_ids)

        recall, ndcg = evaluate(
            model, validation_df, train_seen, num_items, args.k, device
        )
        print(
            f"epoch={epoch:02d} loss={total_loss / total_examples:.4f} "
            f"val_recall@{args.k}={recall:.4f} val_ndcg@{args.k}={ndcg:.4f}"
        )
        if recall > best_recall:
            best_recall = recall
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}

    assert best_state is not None
    model.load_state_dict(best_state)
    model.to(device)

    # For test-time evaluation, both training and validation interactions are seen.
    test_seen = interaction_sets(pd.concat([train_df, validation_df]))
    recall, ndcg = evaluate(model, test_df, test_seen, num_items, args.k, device)
    print(f"test_recall@{args.k}={recall:.4f} test_ndcg@{args.k}={ndcg:.4f}")

    checkpoint_path = Path(args.checkpoint)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "num_users": num_users,
            "num_items": num_items,
            "embedding_dim": args.embedding_dim,
            "hidden_dim": args.hidden_dim,
        },
        checkpoint_path,
    )
    print(f"Saved checkpoint to {checkpoint_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data/movielens-100k")
    parser.add_argument("--checkpoint", default="artifacts/two_tower_movielens.pt")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--embedding-dim", type=int, default=64)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.07)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
