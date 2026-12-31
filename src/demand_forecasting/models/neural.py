"""One small neural network for all products: an encoder over 56 past days and a head per target day.

The encoder is an LSTM or a stack of dilated Conv1D layers. Everything else is shared, so the two
can be compared directly.
"""

import numpy as np
import torch
from torch import Tensor, nn

from demand_forecasting import config
from demand_forecasting.data import Panel

CONTEXT = 56
TWEEDIE_POWER = 1.1


class ConvEncoder(nn.Module):
    """Causal Conv1D layers with dilation 1, 2, 4, 8, 16: together they see 63 days back."""

    def __init__(self, inputs: int, hidden: int):
        super().__init__()
        self.first = nn.Conv1d(inputs, hidden, 1)
        self.dilations = (1, 2, 4, 8, 16)
        self.layers = nn.ModuleList([nn.Conv1d(hidden, hidden, 3, dilation=d) for d in self.dilations])

    def forward(self, x: Tensor) -> Tensor:  # (batch, days, inputs) -> (batch, hidden)
        x = self.first(x.transpose(1, 2))
        for layer, dilation in zip(self.layers, self.dilations, strict=True):
            padded = nn.functional.pad(x, (2 * dilation, 0))  # pad the past, never the future
            x = x + torch.relu(layer(padded))
        return x[:, :, -1]


class LSTMEncoder(nn.Module):
    def __init__(self, inputs: int, hidden: int):
        super().__init__()
        self.lstm = nn.LSTM(inputs, hidden, num_layers=2, batch_first=True, dropout=0.1)

    def forward(self, x: Tensor) -> Tensor:
        output, _ = self.lstm(x)
        return output[:, -1]


class DemandNet(nn.Module):
    def __init__(self, encoder: str, past_inputs: int, future_inputs: int, stores: int, depts: int):
        super().__init__()
        hidden = 128
        self.encoder = (LSTMEncoder if encoder == "lstm" else ConvEncoder)(past_inputs, hidden)
        self.store = nn.Embedding(stores, 4)
        self.dept = nn.Embedding(depts, 8)
        self.step = nn.Embedding(config.HORIZON, 8)
        static = hidden + 4 + 8 + 2  # two levels: log of the scale and the yearly mean relative to it
        self.head = nn.Sequential(
            nn.Linear(static + 8 + future_inputs, 128), nn.ReLU(), nn.Dropout(0.1), nn.Linear(128, 1)
        )

    def forward(self, past: Tensor, future: Tensor, levels: Tensor, store: Tensor, dept: Tensor) -> Tensor:
        static = torch.cat([self.encoder(past), self.store(store), self.dept(dept), levels], dim=1)
        steps = self.step.weight.expand(len(past), -1, -1)
        static = static[:, None, :].expand(-1, config.HORIZON, -1)
        return self.head(torch.cat([static, steps, future], dim=2)).squeeze(2)


def tweedie_loss(log_mean: Tensor, y: Tensor, power: float = TWEEDIE_POWER) -> Tensor:
    """Same objective as in LightGBM, so the two models chase the same goal."""
    fit = y * torch.exp((1 - power) * log_mean) / (1 - power)
    return torch.exp((2 - power) * log_mean) / (2 - power) - fit


class PanelTensors:
    """The panel on one device, with windows cut out by index."""

    def __init__(self, panel: Panel, device: torch.device):
        price = panel.price
        filled = np.where(np.isfinite(price), price, 0)
        weekday = np.eye(7, dtype=np.float32)[panel.calendar["weekday"].to_numpy()]
        event = (panel.calendar["event_type"] != "none").to_numpy(dtype=np.float32)
        self.sales = torch.tensor(panel.sales, device=device)
        self.price = torch.tensor(filled, dtype=torch.float32, device=device)
        self.snap = torch.tensor(panel.snap(), device=device)
        self.calendar = torch.tensor(np.column_stack([weekday, event]), device=device)
        self.store = self._codes(panel, "store_id", device)
        self.dept = self._codes(panel, "dept_id", device)
        self.device = device

    @staticmethod
    def _codes(panel: Panel, column: str, device: torch.device) -> Tensor:
        codes = panel.items[column].astype("category").cat.codes.to_numpy().astype(np.int64)
        return torch.tensor(codes, device=device)

    def window(self, series: Tensor, origin: Tensor) -> tuple[Tensor, ...]:
        """Network inputs and the scale. Sales are read only from days before each origin."""
        past_days = origin[:, None] + torch.arange(-CONTEXT, 0, device=self.device)
        next_days = origin[:, None] + torch.arange(config.HORIZON, device=self.device)
        row = series[:, None]
        past_sales = self.sales[row, past_days]
        scale = past_sales.mean(dim=1, keepdim=True) + 0.1
        year = self.sales[row, origin[:, None] + torch.arange(-364, 0, device=self.device)].mean(1, True)
        price_level = self.price[row, past_days].amax(dim=1, keepdim=True).clamp(min=0.01)

        def known(days: Tensor) -> Tensor:
            relative_price = self.price[row, days] / price_level
            return torch.cat(
                [self.calendar[days], self.snap[row, days][..., None], relative_price[..., None]], dim=2
            )

        past = torch.cat([torch.log1p(past_sales / scale)[..., None], known(past_days)], dim=2)
        levels = torch.cat([torch.log(scale), torch.log((year + 0.1) / scale)], dim=1)
        return past, known(next_days), levels, scale


class NeuralForecaster:
    def __init__(self, encoder: str, steps: int = 3000, batch: int = 1024, device: str | None = None):
        self.name = encoder
        self.params = {
            "steps": steps,
            "batch": batch,
            "context_days": CONTEXT,
            "tweedie_power": TWEEDIE_POWER,
        }
        self.steps = steps
        self.batch = batch
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net: DemandNet | None = None
        self._cache: tuple[Panel, PanelTensors] | None = None

    def _panel(self, panel: Panel) -> PanelTensors:
        if self._cache is None or self._cache[0] is not panel:
            self._cache = (panel, PanelTensors(panel, self.device))
        return self._cache[1]

    def fit(self, panel: Panel, cutoff: int) -> None:
        torch.manual_seed(config.SEED)
        data = self._panel(panel)
        stores, depts = panel.items["store_id"].nunique(), panel.items["dept_id"].nunique()
        self.net = DemandNet(self.name, past_inputs=11, future_inputs=10, stores=stores, depts=depts)
        self.net.to(self.device).train()
        optimizer = torch.optim.AdamW(self.net.parameters(), lr=2e-3, weight_decay=1e-4)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=2e-3, total_steps=self.steps)

        last = cutoff - config.HORIZON  # the whole target window has to end before the cutoff
        first = max(364, last - 2 * 364)
        ahead = torch.arange(config.HORIZON, device=self.device)
        for _ in range(self.steps):
            series = torch.randint(panel.n_series, (self.batch,), device=self.device)
            origin = torch.randint(first, last + 1, (self.batch,), device=self.device)
            past, future, levels, scale = data.window(series, origin)
            target_days = origin[:, None] + ahead
            y = data.sales[series[:, None], target_days]
            on_sale = data.price[series[:, None], target_days] > 0
            relative = self.net(past, future, levels, data.store[series], data.dept[series])
            log_mean = relative + torch.log(scale)
            loss = tweedie_loss(log_mean, y)[on_sale].mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(self.net.parameters(), 1.0)
            optimizer.step()
            schedule.step()

    @torch.no_grad()
    def predict(self, panel: Panel, origin: int) -> np.ndarray:
        if self.net is None:
            raise RuntimeError("Fit the model first")
        self.net.eval()
        data = self._panel(panel)
        parts = []
        for series in torch.arange(panel.n_series, device=self.device).split(4096):
            past, future, levels, scale = data.window(series, torch.full_like(series, origin))
            log_mean = self.net(past, future, levels, data.store[series], data.dept[series])
            parts.append(torch.exp(log_mean) * scale)
        return torch.cat(parts).cpu().numpy().astype(np.float32)
