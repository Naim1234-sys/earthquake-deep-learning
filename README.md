# Earthquakes: forecasting activity and protecting buildings

![tests](https://github.com/Naim1234-sys/earthquake-deep-learning/actions/workflows/tests.yml/badge.svg)

Two questions, one project:

1. Can a neural network forecast how many earthquakes a region will have next month?
2. How does a small moving mass at the top of a building reduce its vibrations?

It began as my research project (TIPE) in preparatory classes, later rebuilt in PyTorch on public data.

## 1. Forecasting

**Data:** 17,553 earthquakes of magnitude 4.5 or more around Japan, 1973 to 2022, from the [USGS catalogue](https://earthquake.usgs.gov/fdsnws/event/1/). The area is split into 9 regions, and each model sees the last 24 months.

```mermaid
flowchart LR
    A[24 months of counts] --> B[Conv1D: short patterns] --> C[BiLSTM: order in time] --> D[Attention: which months matter] --> E[Next month]
```

![Forecast](docs/forecast.png)

| Method | RMSE (log scale) | R² |
|---|---|---|
| Last month | 0.660 | 0.436 |
| Average of 12 months | 0.526 | 0.642 |
| Random forest | 0.519 | 0.652 |
| **CNN + BiLSTM + attention** | **0.512** | **0.661** |
| Ridge regression | 0.511 | 0.662 |

**The network does not beat a simple linear model.** On this data, extra complexity brings nothing measurable. Sudden peaks, such as a large earthquake and its aftershocks, are not anticipated by any method here. Nothing in this project predicts the date, place or size of a single earthquake.

The test years come after the training years. A random split would let the model see the future and could give a better-looking but false score.

## 2. Tuned mass damper

![Damper](docs/damper.png)

When the force acts at the building's own frequency, movement is amplified 50 times in this model. A damper weighing 5% of the building, tuned with Den Hartog's formulas, brings that down to about 6. The tests check the calculation against the theoretical value.

## Run it

```bash
pip install -r requirements.txt
python -m quakes.train     # about 2 minutes on a laptop, no GPU
python -m quakes.damper
```
