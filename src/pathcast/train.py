"""Train the forecaster: uv run python -m pathcast.train"""

import argparse
import copy
import math
from pathlib import Path

import torch

from pathcast.data import OBSERVED, load_windows
from pathcast.forecaster import Forecaster, constant_velocity, displacement_errors


def rotate(batch: torch.Tensor) -> torch.Tensor:
    """Turn each path by a random angle, so the model does not learn street directions."""
    angle = torch.rand(len(batch), device=batch.device) * 2 * math.pi
    cos, sin = angle.cos(), angle.sin()
    matrix = torch.stack([cos, -sin, sin, cos], dim=1).view(-1, 2, 2)
    return batch @ matrix


@torch.no_grad()
def evaluate(model, windows: torch.Tensor) -> tuple[float, float]:
    return displacement_errors(model(windows[:, :OBSERVED]), windows[:, OBSERVED:])


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the trajectory forecaster.")
    parser.add_argument("--data", type=Path, default=Path("data/eth"))
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--output", type=Path, default=Path("outputs/forecaster.pt"))
    args = parser.parse_args()

    torch.manual_seed(0)
    train, val, test = (
        torch.from_numpy(load_windows(args.data / split)) for split in ("train", "val", "test")
    )
    print(f"windows: train {len(train)}, val {len(val)}, test {len(test)}")

    model = Forecaster()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs)
    best_ade, best_state = math.inf, None

    for epoch in range(1, args.epochs + 1):
        model.train()
        for index in torch.randperm(len(train)).split(128):
            batch = rotate(train[index])
            predicted = model(batch[:, :OBSERVED])
            loss = torch.linalg.norm(predicted - batch[:, OBSERVED:], dim=-1).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        schedule.step()

        model.eval()
        ade, fde = evaluate(model, val)
        if ade < best_ade:  # keep the best epoch by validation, never by test
            best_ade, best_state = ade, copy.deepcopy(model.state_dict())
        print(f"epoch {epoch:3d}  val ADE {ade:.3f}  FDE {fde:.3f}")

    model.load_state_dict(best_state)
    model.eval()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, args.output)

    print("\n              ADE (m)  FDE (m)")
    for split, windows in (("val", val), ("test (ETH)", test)):
        for name, predictor in (("constant vel.", constant_velocity), ("transformer", model)):
            ade, fde = evaluate(predictor, windows)
            print(f"{split:11s} {name:14s} {ade:.3f}  {fde:.3f}")


if __name__ == "__main__":
    main()
