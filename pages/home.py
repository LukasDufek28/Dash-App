import os
import plotly.graph_objects as go
from dash import html, dcc, Input, Output, State, callback
import dash

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from backend.train_ann import train_and_log, list_runs


dash.register_page(__name__, path="/")


# Default dataset URL used in the input field
DEFAULT_URL = "https://raw.githubusercontent.com/JayantGoel001/Heart-Disease-Classification/master/heart.csv"


def _sanitize_name(name: str) -> str:
    s = str(name).strip().lower().replace(" ", "-")
    allowed = [c for c in s if (c.isalnum() or c in ("-", "_"))]
    return "".join(allowed) or "data"


def dataset_name_from_url_local(url: str) -> str:
    try:
        from urllib.parse import urlparse
        import os as _os
        p = urlparse(url)
        base = _os.path.basename((p.path or "").rstrip("/"))
        stem, _ext = _os.path.splitext(base)
        return _sanitize_name(stem or base or "data")
    except Exception:
        return "data"


def base_dir_from_url(url: str) -> str:
    return os.path.join("runs", dataset_name_from_url_local(url))


def read_scalars(run_dir: str):
    if not run_dir or not os.path.isdir(run_dir):
        return {}
    ea = EventAccumulator(run_dir)
    ea.Reload()
    available = set(ea.Tags().get("scalars", []))

    def pick_tag(candidates):
        for t in candidates:
            if t in available:
                return t
        return None

    tags = {
        "train_loss": pick_tag(["train/loss", "loss/train"]),
        "val_loss": pick_tag(["val/loss", "validation/loss", "loss/val", "loss/validation"]),
        "val_acc": pick_tag(["val/accuracy", "validation/accuracy", "accuracy/val", "accuracy/validation"]),
        "test_loss": pick_tag(["test/loss", "loss/test"]),
        "test_acc": pick_tag(["test/accuracy", "accuracy/test"]),
    }

    series = {}
    for key, tag in tags.items():
        if tag is None:
            series[key] = ([], [])
        else:
            scalars = ea.Scalars(tag)
            steps = [e.step for e in scalars]
            values = [e.value for e in scalars]
            series[key] = (steps, values)

    return series


layout = html.Div([
    html.Div([
        html.H2("Train a model"),
        html.Div([
            html.Label("Dataset URL (CSV)"),
            dcc.Input(id="in-url", type="text", value=DEFAULT_URL, style={"width": "100%"}),
        ], className="form-row"),
        html.Div([
            html.Label("Target column"),
            dcc.Input(id="in-target", type="text", value="target"),
        ], className="form-row"),
        html.Div([
            html.Label("Epochs"),
            dcc.Input(id="in-epochs", type="number", min=1, step=1, value=20),
        ], className="form-row"),
        html.Div([
            html.Label("Learning rate"),
            dcc.Input(id="in-lr", type="number", min=1e-6, step=1e-4, value=1e-3),
        ], className="form-row"),
        html.Div([
            html.Label("Batch train"),
            dcc.Input(id="in-bt", type="number", min=1, step=1, value=32),
        ], className="form-row"),
        html.Div([
            html.Label("Batch eval"),
            dcc.Input(id="in-be", type="number", min=1, step=1, value=128),
        ], className="form-row"),
        html.Button("Start training", id="btn-train", n_clicks=0),
        html.Div(id="train-status", className="status")
    ], className="card"),

    html.Div([
        html.H2("Runs"),
        dcc.Dropdown(
            id="run-select",
            options=[{"label": os.path.basename(p), "value": p} for p in list_runs(base_dir_from_url(DEFAULT_URL))],
            placeholder="Select a run",
            value=None
        ),
        html.Button("Refresh runs", id="btn-refresh", n_clicks=0),
    ], className="card"),

    html.Div([
        html.H2("Metrics"),
        dcc.Graph(id="fig-loss"),
        dcc.Graph(id="fig-acc"),
    ], className="card"),

    dcc.Store(id="last-run", data=None)
])


@callback(
    Output("train-status", "children"),
    Output("last-run", "data"),
    Output("run-select", "options"),
    Output("run-select", "value"),
    Input("btn-train", "n_clicks"),
    Input("in-url", "value"),
    Input("btn-refresh", "n_clicks"),
    State("in-target", "value"),
    State("in-epochs", "value"),
    State("in-lr", "value"),
    State("in-bt", "value"),
    State("in-be", "value"),
    State("run-select", "value"),
    prevent_initial_call=True,
)
def update_runs_and_training(n_clicks_train, url, _n_clicks_refresh, target, epochs, lr, bt, be, current_value):
    ctx = dash.callback_context
    # Default base dir from URL
    url = url or DEFAULT_URL
    base_dir = base_dir_from_url(url)

    if ctx.triggered:
        trig_id = ctx.triggered[0]["prop_id"].split(".")[0]
    else:
        trig_id = None

    # If the train button triggered, run training and then refresh runs list
    if trig_id == "btn-train":
        try:
            res = train_and_log(
                data_url=str(url).strip(),
                target_col=str(target).strip(),
                log_dir_base=base_dir,
                epochs=int(epochs),
                lr=float(lr),
                batch_train=int(bt),
                batch_eval=int(be),
            )
            runs = list_runs(base_dir)
            options = [{"label": os.path.basename(p), "value": p} for p in runs]
            return (
                f"Done. Test acc={res['test_acc']:.3f}, loss={res['test_loss']:.3f} (device {res['device']})",
                res["log_dir"],
                options,
                res["log_dir"],
            )
        except Exception as e:
            return (f"Error: {e}", None, dash.no_update, dash.no_update)

    # Otherwise, URL changed or Refresh clicked: just update run options/value
    runs = list_runs(base_dir)
    options = [{"label": os.path.basename(p), "value": p} for p in runs]
    value = current_value if current_value in runs else (runs[0] if runs else None)
    return dash.no_update, dash.no_update, options, value


@callback(
    Output("fig-loss", "figure"),
    Output("fig-acc", "figure"),
    Input("run-select", "value"),
    Input("btn-refresh", "n_clicks"),
    State("run-select", "value"),
)
def update_figures(selected_run, _refresh_clicks, current_value):
    run_dir = selected_run or current_value
    if not run_dir:
        return go.Figure(), go.Figure()

    series = read_scalars(run_dir)
    # Loss figure
    fig_loss = go.Figure()
    steps, vals = series.get("train_loss", ([], []))
    if steps:
        fig_loss.add_trace(go.Scatter(x=steps, y=vals, mode="lines", name="train/loss"))
    steps, vals = series.get("val_loss", ([], []))
    if steps:
        fig_loss.add_trace(go.Scatter(x=steps, y=vals, mode="lines", name="val/loss"))
    steps, vals = series.get("test_loss", ([], []))
    if steps:
        fig_loss.add_trace(go.Scatter(x=steps, y=vals, mode="markers", name="test/loss"))
    fig_loss.update_layout(title=f"Loss — {os.path.basename(run_dir)}", xaxis_title="epoch", yaxis_title="loss")

    # Accuracy figure
    fig_acc = go.Figure()
    steps, vals = series.get("val_acc", ([], []))
    if steps:
        fig_acc.add_trace(go.Scatter(x=steps, y=vals, mode="lines", name="val/accuracy"))
    steps, vals = series.get("test_acc", ([], []))
    if steps:
        fig_acc.add_trace(go.Scatter(x=steps, y=vals, mode="markers", name="test/accuracy"))
    fig_acc.update_layout(title=f"Accuracy — {os.path.basename(run_dir)}", xaxis_title="epoch", yaxis_title="accuracy")

    return fig_loss, fig_acc
