# Demand forecasting: what is a better forecast worth?

[![CI](https://github.com/miikoolaj/demand-forecasting/actions/workflows/ci.yml/badge.svg)](https://github.com/miikoolaj/demand-forecasting/actions/workflows/ci.yml)

Daily demand forecasts for 3,049 products in three Walmart stores (public M5 data), followed by the question a warehouse manager would ask: **how much stock does the better forecast save at the same availability?**

**Answer: 6% less stock than with exponential smoothing, with the same 95% of demand served.** Chronos-3, a pretrained model I used without any training, did best: $283,000 on the shelves instead of $302,000. LightGBM, which I trained, saves 4%.

**[Try it in the browser](https://miikoolaj.github.io/demand-forecasting/):** pick a product and compare the forecast and the order with what the store really sold.

![Stock needed to serve 95% of demand](figures/stock_change.png)

**Stack:** Python, LightGBM, PyTorch (LSTM, Conv1D), Chronos-3, MLflow, FastAPI, Docker, Terraform (Azure), GitHub Actions

## Results

Two test windows of 28 days (28 March to 22 May 2016). Models and settings were chosen on three earlier windows.

| Model | WRMSSE | 10-day error | Stock for 95% of demand |
|---|---|---|---|
| Last week repeated | 1.085 | 39.7% | +18.6% (15.8 to 20.4) |
| Four-week average by weekday | 0.814 | 33.0% | +1.9% (1.1 to 2.5) |
| Exponential smoothing | 0.807 | 32.2% | $301,600 |
| Conv1D | 0.799 | 30.7% | −2.8% (−4.5 to −1.6) |
| LSTM | 0.798 | 30.6% | −3.4% (−5.0 to −2.4) |
| LightGBM | 0.798 | 31.9% | −4.0% (−5.8 to −2.8) |
| Chronos-3 small, no training | 0.801 | 30.7% | **−6.1%** (−8.0 to −5.1) |
| Average of LightGBM, LSTM and Chronos-3 | **0.792** | **30.5%** | −5.9% (−7.7 to −4.9) |

- **WRMSSE** is the M5 competition metric at product level: below 1 means better than repeating yesterday's sales, with more weight on products that earn more.
- **10-day error** is the sum of absolute errors of the ten-day total divided by sales. An order has to cover ten days, so this error matters most here.
- **Stock** is the average value on the shelves of the three stores needed to serve 95% of demand, compared with exponential smoothing. The brackets hold a 95% bootstrap interval over products.

**Accuracy alone would have picked the wrong model.** LightGBM and both networks have a slightly better WRMSSE than Chronos-3, and still need 2 to 4% more stock.

**The baseline decides how good a result looks.** Chronos-3 saves 21% against "last week repeated", 8% against a four-week average and 6% against exponential smoothing. I report the last number, because smoothing is the best of the simple methods.

**The gain does not come from one lucky month.** The same comparison in four separate windows, the first two of which were also used to choose settings:

| 28 days from | LightGBM | LSTM | Chronos-3 |
|---|---|---|---|
| 1 February 2016 | −3.2% | −3.7% | −6.1% |
| 29 February | −5.0% | −5.5% | −6.7% |
| 28 March | −1.8% | −3.0% | −5.5% |
| 25 April | −7.1% | −4.3% | −7.4% |

Chronos-3 saves 6 to 7% in each of the three stores. LightGBM saves about 5% in California and Wisconsin, but in Texas its gain could be zero (−4.2 to +0.5%).

![Stock against availability](figures/stock_vs_availability.png)

### Empty shelves

![Forecasts with and without the empty-shelf rule](figures/empty_shelf.png)

M5 records sales and does not mark days when the shelf was empty. The best-selling product of the Californian store once sold nothing for 31 days, most likely because there was nothing to sell. A year later LightGBM read that gap as a quiet season: it expected 19 units a day and the store sold 53.

[My rule](src/demand_forecasting/features.py) now hides a run of zeros from the model when it lasts at least a week and the product would normally have sold 20 units or more in that time. One day in ten disappears this way. The forecast for that week becomes 47 units a day, and across all products LightGBM needs 1.5% less stock (0.5 to 2.6%).

Its 10-day error went up, from 31.0% to 31.9%. The new forecasts are higher, while the recorded sales they are compared with still contain the empty shelves. I found the problem on the test period, so the gain may be a little optimistic. The rule itself was chosen on the earlier windows, where it saved 2.0%.

## How it works

```mermaid
flowchart LR
    M5[M5 sales, prices,<br/>calendar] --> F[Forecasts from<br/>weekly origins]
    F --> E[Accuracy]
    F --> S[Safety margin from<br/>the model's past errors]
    S --> R[56 days of simulated<br/>weekly ordering]
    R --> C[Stock vs availability]
    S --> P[Nightly plan:<br/>forecasts and margins]
    P --> A[API: how much<br/>to order today]
```

**Backtest.** Every model is refitted at five cutoffs. Between refits it gets new sales each week, as it would in production. Features are computed from sales cut at the forecast day, so they cannot use the future. [A test](tests/test_models.py) replaces all future sales with 999 and checks that no forecast changes.

**Ordering.** Each store orders weekly and the delivery takes three days, so an order has to last ten days. The rule is "order up to forecast plus safety margin". Unserved demand is lost.

**Safety margin.** The usual formula assumes normally distributed errors, and here they are skewed. I use quantiles of the model's own past errors, scaled by how variable each product is. The same rule applies to every model, so the comparison shows the value of the forecast alone.

**API.** The model runs once a night and [stores a plan](src/demand_forecasting/plan.py): forecasts and margins for every product. The API only reads it. The best model then costs as little to serve as the simplest one, the image has no machine learning library in it, and the container answers from 50 MB of memory.

## Decisions worth explaining

**Mean, not median.** Chronos-3 returns quantiles and the median is the usual point forecast. A product that sells on 4 days out of 10 has a median of 0, and ten zeros still add up to 0. I average 50 quantiles instead.

**Same loss for trees and networks.** LightGBM, the LSTM and the Conv1D network all minimise the Tweedie loss, which fits sales with many zeros and a long tail. Differences come from the models, not from their goals.

**Compare along the whole curve.** At a single setting one model holds less stock but also runs out more often. So I run each model at 16 service levels and compare stock at equal availability.

**The margin matters too.** With the same exponential smoothing, the textbook margin (from the standard deviation of the last four weeks) needs $309,700 of stock and mine $301,600, which is 2.6% less (1.8 to 3.2%). My first margin ignored how variable each product is and lost to the textbook on the validation windows, so I replaced it.

## Limits

- The empty-shelf rule finds only long gaps in products that sell fast. The networks and Chronos-3 still see every zero.
- The trained models know prices and events of the coming four weeks, as a store with a price plan would. Chronos-3 sees past sales only.
- The margin is shared by all products. For those selling more than ten units a day the promised 95% turned out to be 94% with Chronos-3 and 92% with LightGBM.
- Three stores and four months in spring say nothing about Christmas or other chains.
- The simulation has no pack sizes, expiry dates or late deliveries. Stock is valued at selling prices because M5 has no purchase costs.
- I tuned little: a few LightGBM settings, one configuration and one random seed per network.
- M5 is a public benchmark. The Chronos-3 authors [state](https://huggingface.co/amazon/chronos-3-small#training-data) that they removed all fev-bench series, M5 among them, from its training data. I rely on that statement.

## Run it

The API needs nothing but Docker, because a plan for the first days after the data is in the repository:

```bash
make docker
docker run -p 8000:8000 demand-forecasting

curl localhost:8000/orders -H 'content-type: application/json' \
  -d '{"store": "TX_1", "item": "FOODS_3_586", "on_hand": 120, "on_the_way": 40}'
# {"order": 463, "target_level": 623, "forecast": 540.82}
```

Everything else, from the data to the figures:

```bash
make install      # Python 3.12+
make data         # downloads M5 from Zenodo (48 MB)
make backtest     # all models, about 40 minutes on a laptop with an RTX 3060
make report       # results/results.json and the figures
make plan         # the nightly job with Chronos-3
make check        # lint, types and tests, without data or GPU
```

MLflow keeps every run in a local file: `mlflow ui --backend-store-uri sqlite:///mlflow.db` (needs the full `mlflow` package).

[infra/main.tf](infra/main.tf) describes the API on Azure Container Apps: one small container that sleeps while nobody calls it. It is checked with `terraform validate` and `terraform test`, a dry run without an account, but not deployed.

## Data

M5 Forecasting Accuracy, M Open Forecasting Center and Walmart, 2020, [Zenodo](https://zenodo.org/records/12636070), CC BY 4.0. The repository holds only what is derived from it: the plan for the API and twelve weeks of sales of 900 products for the demo page.
