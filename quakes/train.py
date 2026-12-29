"""python -m quakes.train : trains the network and compares it with simple methods."""

import copy
import json
from pathlib import Path

import matplotlib
import numpy as np
import torch
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge

from .data import make_windows, monthly_counts, time_split
from .model import QuakeNet

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def fit_network(X, y, X_val, y_val, seed, epochs=100, patience=10):
    torch.manual_seed(seed)
    model = QuakeNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = torch.nn.MSELoss()
    X, y, X_val, y_val = (torch.tensor(a, dtype=torch.float32) for a in (X, y, X_val, y_val))
    best, best_state, waited = float("inf"), None, 0
    for _ in range(epochs):
        model.train()
        for batch in torch.randperm(len(X)).split(64):
            optimizer.zero_grad()
            loss_fn(model(X[batch]), y[batch]).backward()
            optimizer.step()
        model.eval()
        with torch.no_grad():
            val = loss_fn(model(X_val), y_val).item()
        if val < best:
            best, best_state, waited = val, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= patience:
                break
    model.load_state_dict(best_state)
    return model.eval()


def scores(y, predicted) -> dict:
    error = predicted - y
    return {"rmse": round(float(np.sqrt((error**2).mean())), 3),
            "mae": round(float(np.abs(error).mean()), 3),
            "r2": round(float(1 - (error**2).sum() / ((y - y.mean()) ** 2).sum()), 3)}


def main(seeds=(0, 1, 2)) -> None:
    counts = monthly_counts()
    series = np.log1p(counts.to_numpy(dtype=float))  # counts are very skewed (2011: Tohoku)
    X, y, when = make_windows(series)
    train, val, test = time_split(when, len(series))
    mean, std = X[train].mean(), X[train].std()  # scaling learnt on the past only

    predictions = {
        "last month": X[test][:, -1],
        "average of 12 months": X[test][:, -12:].mean(axis=1),
        "ridge regression": Ridge().fit(X[train], y[train]).predict(X[test]),
        "random forest": RandomForestRegressor(300, min_samples_leaf=5, random_state=0, n_jobs=2)
        .fit(X[train], y[train]).predict(X[test]),
    }
    runs = []
    for seed in seeds:
        net = fit_network((X[train] - mean) / std, y[train], (X[val] - mean) / std, y[val], seed)
        with torch.no_grad():
            runs.append(net(torch.tensor((X[test] - mean) / std, dtype=torch.float32)).numpy())
    predictions["CNN + BiLSTM + attention"] = np.mean(runs, axis=0)

    results = {name: scores(y[test], p) for name, p in predictions.items()}
    folder = Path("docs")
    folder.mkdir(exist_ok=True)
    (folder / "metrics.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2))

    # Chart: the busiest region over the test years, plus the error of each method
    region = int(counts.sum().idxmax())
    rows = np.arange(test.sum()).reshape(-1, series.shape[1])[:, region]
    months = counts.index[when[test][rows]].to_timestamp()
    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4), width_ratios=[3, 2])
    left.plot(months, np.expm1(y[test][rows]), color="#94a3b8", label="Observed")
    left.plot(months, np.expm1(predictions["CNN + BiLSTM + attention"][rows]), color="#b45309",
              label="Network")
    left.set(title="Busiest region, test years", ylabel="Earthquakes per month (M 4.5+)")
    left.legend(frameon=False)
    names = sorted(results, key=lambda n: -results[n]["rmse"])
    bars = right.barh(names, [results[n]["rmse"] for n in names],
                      color=["#b45309" if "CNN" in n else "#94a3b8" for n in names])
    right.bar_label(bars, padding=3)
    right.set(title="Test error (RMSE on log scale, lower is better)", xticks=[])
    for ax in (left, right):
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / "forecast.png", dpi=150)


if __name__ == "__main__":
    main()
