# src/dashboard_dash.py
import os
from pathlib import Path
import pandas as pd
import joblib
import plotly.graph_objs as go
from src.features import create_features, create_features_for_single, FEATURES
from src.metrics import daily_summary, remaining_budget

import dash
from dash import html, dcc, Input, Output, State

BASE = Path(__file__).parents[1]
DATA_PATH = BASE / "data" / "energy_canonical_5min.csv"   # ⚠ updated
MODEL_PATH = BASE / "models" / "final_model.joblib"
ANOM_PATH = BASE / "models" / "anomaly_model.joblib"

PRIMARY = "#0b5cff"
BG = "#f7f9fb"
CARD_BG = "#ffffff"
TEXT_MUTED = "#6b7280"

app = dash.Dash(__name__, title="Smart Energy Dashboard", suppress_callback_exceptions=True)
server = app.server


def load_data(path=DATA_PATH):
    df = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp").sort_index()
    df = df.resample("2min").mean().ffill()  # ⚠ 2-minute cadence
    if "power_exported_kW" not in df.columns:
        df["power_exported_kW"] = 0.0
    return df


df = load_data()

MODEL_BUNDLE = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
ANOM_BUNDLE = joblib.load(ANOM_PATH) if ANOM_PATH.exists() else None


def kpi_cards(df):
    s = daily_summary(df)
    return html.Div([
        html.Div([
            html.Div("Latest (kW)", style={"color":TEXT_MUTED,"font-size":"12px"}),
            html.H3(f"{df['power_consumed_kW'].iloc[-1]:.2f}")
        ], style={"background":CARD_BG,"padding":"12px","border-radius":"8px","min-width":"160px"}),
        html.Div([
            html.Div("24h Avg (kW)", style={"color":TEXT_MUTED,"font-size":"12px"}),
            html.H3(f"{s['avg_power_kW']:.2f}")
        ], style={"background":CARD_BG,"padding":"12px","border-radius":"8px","min-width":"160px","margin-left":"12px"}),
        html.Div([
            html.Div("24h Peak (kW)", style={"color":TEXT_MUTED,"font-size":"12px"}),
            html.H3(f"{s['peak_power_kW']:.2f}")
        ], style={"background":CARD_BG,"padding":"12px","border-radius":"8px","min-width":"160px","margin-left":"12px"}),
        html.Div([
            html.Div("24h Export (kWh)", style={"color":TEXT_MUTED,"font-size":"12px"}),
            html.H3(f"{s['exported_today_kWh']:.2f}")
        ], style={"background":CARD_BG,"padding":"12px","border-radius":"8px","min-width":"200px","margin-left":"12px"})
    ], style={"display":"flex","align-items":"center","margin-bottom":"12px"})


def create_time_series_trace(x, y, name, color=PRIMARY, width=2):
    return go.Scatter(x=x, y=y, mode="lines", name=name,
                      line=dict(color=color, width=width), hoverinfo="x+y")


sidebar = html.Div([
    html.H2("Smart Energy", style={"color":PRIMARY,"margin-bottom":"6px"}),
    html.Div("Energy Analytics", style={"color":TEXT_MUTED,"font-size":"13px"}),
    html.Label("Date range"),
    dcc.DatePickerRange(
        id="date-range",
        start_date=(df.index.max() - pd.Timedelta(days=7)).date(),
        end_date=df.index.max().date(),
        display_format="YYYY-MM-DD"
    ),
    html.Br(), html.Br(),
    html.Button("Update", id="update-btn", n_clicks=0,
                style={"background":PRIMARY,"color":"white","padding":"8px 12px","border-radius":"6px"}),
    html.Hr(),
    html.Div("Model: " + ("Loaded" if MODEL_BUNDLE else "Not loaded"),
             style={"color":PRIMARY if MODEL_BUNDLE else "#c0392b","font-weight":"600"}),
    html.Div("Dataset: " + str(df.index.min().date()) + " → " + str(df.index.max().date()),
             style={"font-size":"12px","color":TEXT_MUTED}),
], style={"position":"fixed","left":0,"top":0,"bottom":0,"width":"260px","padding":"18px","background":CARD_BG})


content = html.Div([
    kpi_cards(df),
    dcc.Tabs(id="tabs", value="overview", children=[
        dcc.Tab(label="Overview", value="overview"),
        dcc.Tab(label="Forecast", value="forecast"),
        dcc.Tab(label="Anomalies", value="anomalies")
    ]),
    html.Div(id="tab-content", style={"margin-top":"12px"})
], style={"margin-left":"300px","padding":"20px"})


app.layout = html.Div([sidebar, content], style={"background":BG,"min-height":"100vh"})


@app.callback(
    Output("tab-content", "children"),
    Input("tabs", "value"),
    State("date-range", "start_date"),
    State("date-range", "end_date")
)
def render_tab(tab, start_date, end_date):
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(minutes=1)
    dff = df.loc[start:end]

    if tab == "overview":
        fig = go.Figure()
        fig.add_trace(create_time_series_trace(dff.index, dff["power_consumed_kW"], "Consumed", color=PRIMARY))
        fig.add_trace(create_time_series_trace(dff.index, dff["power_exported_kW"], "Exported", color="#00b894"))
        fig.update_layout(margin=dict(l=8,r=8,t=34,b=8), plot_bgcolor="white")
        return dcc.Graph(figure=fig, config={"displayModeBar":False})

    if tab == "forecast":
        if MODEL_BUNDLE is None:
            return html.Div("Model not loaded.", style={"color":"#c0392b"})
        hist = df.tail(3000)
        last = hist.iloc[-1]
        current = {
            "power_consumed_kW": float(last['power_consumed_kW']),
            "power_exported_kW": float(last.get('power_exported_kW', 0.0)),
            "hour": hist.index[-1].hour,
            "dow": hist.index[-1].dayofweek,
            "lag_1": float(last['power_consumed_kW']),
            "lag_60": float(hist['power_consumed_kW'].iloc[-150]) if len(hist) >= 150 else float(last['power_consumed_kW']),
            "rol_mean_60": float(hist['power_consumed_kW'].tail(150).mean())
        }
        model = MODEL_BUNDLE["model"]
        features = MODEL_BUNDLE["features"]
        preds, idxs = [], []
        steps = int(24*60/2)   # ⚠ 720 steps for 2-min
        next_time = hist.index[-1]
        for i in range(steps):
            next_time = next_time + pd.Timedelta(minutes=2)
            x = [current.get(f, 0.0) for f in features]
            p = model.predict([x])[0]
            preds.append(p)
            idxs.append(next_time)
            current['power_consumed_kW'] = p
            current['lag_1'] = p
            current['rol_mean_60'] = (current['rol_mean_60']*149 + p) / 150.0
            current['lag_60'] = current['lag_1']

        forecast_series = pd.Series(preds, index=idxs)
        recent = df.tail(720)
        fig = go.Figure()
        fig.add_trace(create_time_series_trace(recent.index, recent["power_consumed_kW"], "Recent Actual", color="#44546a"))
        fig.add_trace(create_time_series_trace(forecast_series.index, forecast_series.values, "Forecast (24h)", color=PRIMARY, width=3))
        fig.update_layout(margin=dict(l=8,r=8,t=34,b=8), plot_bgcolor="white")
        return dcc.Graph(figure=fig, config={"displayModeBar":False})

    if tab == "anomalies":
        if MODEL_BUNDLE is None or ANOM_BUNDLE is None:
            return html.Div("Missing model(s).", style={"color":"#c0392b"})
        X = create_features(df)
        preds = MODEL_BUNDLE["model"].predict(X)
        residuals = df.loc[X.index, "power_consumed_kW"].values - preds
        iso = ANOM_BUNDLE.get("iso") if isinstance(ANOM_BUNDLE, dict) else ANOM_BUNDLE
        flags = iso.predict(residuals.reshape(-1,1))
        anom_idx = X.index[flags == -1]
        fig = go.Figure()
        fig.add_trace(create_time_series_trace(df.index, df["power_consumed_kW"], "Consumed", color=PRIMARY))
        fig.add_trace(go.Scatter(x=anom_idx, y=df.loc[anom_idx,"power_consumed_kW"], mode="markers",
                                 marker=dict(color="#e74c3c", size=6), name="Anomaly"))
        fig.update_layout(margin=dict(l=8,r=8,t=34,b=8), plot_bgcolor="white")
        return dcc.Graph(figure=fig, config={"displayModeBar":False})

    return html.Div("Unknown tab")


if __name__ == "__main__":
    app.run(debug=True, port=8050)
