"""Command line: data, backtest, evaluate, demo, plan, serve."""

import json
from typing import Annotated

import typer

from demand_forecasting import config
from demand_forecasting.models import MODEL_NAMES

app = typer.Typer(help=__doc__, no_args_is_help=True)
FORECASTS = config.DATA_DIR / "forecasts"


@app.command()
def data() -> None:
    """Download M5 and prepare the three stores."""
    from demand_forecasting.data import build_panel, download, save_panel

    panel = build_panel(download())
    save_panel(panel)
    typer.echo(f"{panel.n_series} series, {panel.n_days} days")


@app.command()
def backtest(
    models: Annotated[list[str] | None, typer.Argument(help="Models to run; all by default")] = None,
) -> None:
    """Refit the models at every cutoff and store their forecasts."""
    from demand_forecasting import backtest as bt
    from demand_forecasting.data import load_panel
    from demand_forecasting.models import create
    from demand_forecasting.tracking import log_scores, track

    panel = load_panel()
    for name in models or MODEL_NAMES:
        model = create(name)
        with track(name, getattr(model, "params", {})):
            forecasts = bt.run(model, panel)
            bt.save(forecasts, name, FORECASTS)
            log_scores("validation", bt.accuracy(panel, forecasts, config.VALIDATION_CUTOFFS))
            log_scores("test", bt.accuracy(panel, forecasts, config.TEST_CUTOFFS))


@app.command()
def evaluate() -> None:
    """Score the stored forecasts, replay the ordering and draw the figures."""
    from demand_forecasting.data import load_panel
    from demand_forecasting.report import build

    results = build(load_panel(), FORECASTS)
    typer.echo(json.dumps(results["accuracy"], indent=2))


@app.command()
def demo() -> None:
    """Data for the page in docs/, taken from the stored forecasts."""
    from demand_forecasting.data import load_panel
    from demand_forecasting.demo import build

    typer.echo(f"{build(load_panel(), FORECASTS)} products in docs/data.js")


@app.command()
def plan(model: str = "chronos") -> None:
    """The nightly job: forecast from the last day and store what the API needs."""
    from demand_forecasting import plan as planning
    from demand_forecasting.data import load_panel
    from demand_forecasting.models import create

    typer.echo(json.dumps(planning.make(create(model), load_panel()), indent=2))


@app.command()
def serve(port: int = 8000) -> None:
    """Start the API. Interactive docs are at /docs."""
    import uvicorn

    uvicorn.run("demand_forecasting.api:create_app", factory=True, port=port)
