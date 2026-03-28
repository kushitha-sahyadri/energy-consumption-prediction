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
    html.Br(), html.Br(),
    html.Label("Daily budget (kWh)"),
    dcc.Input(id="budget-kwh", type="number", value=250, min=0, step=10,
              style={"width":"100%","padding":"8px","margin-bottom":"12px","border":"1px solid #d1d5db","border-radius":"6px"}),
    html.Label("Query date"),
    dcc.DatePickerSingle(id="query-date",
                         date=df.index.max().date(),
                         display_format="YYYY-MM-DD",
                         style={"width":"100%","margin-bottom":"12px"}),
    html.Label("Short-term horizon"),
    dcc.Dropdown(id="short-term-horizon",
                 options=[
                     {"label": "30 minutes", "value": 30},
                     {"label": "60 minutes", "value": 60},
                     {"label": "120 minutes", "value": 120}
                 ],
                 value=60,
                 clearable=False,
                 style={"width":"100%","margin-bottom":"12px"}),
    html.Label("Predict timestamp"),
    dcc.Input(id="predict-timestamp", type="text",
              placeholder="YYYY-MM-DD HH:MM",
              style={"width":"100%","padding":"8px","margin-bottom":"12px","border":"1px solid #d1d5db","border-radius":"6px"}),
    html.Hr(),
    html.Div("Model: " + ("Loaded" if MODEL_BUNDLE else "Not loaded"),
             style={"color":PRIMARY if MODEL_BUNDLE else "#c0392b","font-weight":"600"}),
    html.Div("Dataset: " + str(df.index.min().date()) + " → " + str(df.index.max().date()),
             style={"font-size":"12px","color":TEXT_MUTED}),
], style={"position":"fixed","left":0,"top":0,"bottom":0,"width":"260px","padding":"18px","background":CARD_BG})


content = html.Div([
    html.Div(id="dashboard-summary"),
    kpi_cards(df),
    dcc.Tabs(id="tabs", value="overview", children=[
        dcc.Tab(label="Overview", value="overview"),
        dcc.Tab(label="Forecast", value="forecast"),
        dcc.Tab(label="Report", value="report"),
        dcc.Tab(label="Anomalies", value="anomalies")
    ]),
    html.Div(id="tab-content", style={"margin-top":"12px"})
], style={"margin-left":"300px","padding":"20px"})


app.layout = html.Div([sidebar, content], style={"background":BG,"min-height":"100vh"})


@app.callback(
    [Output("dashboard-summary", "children"), Output("tab-content", "children")],
    [Input("tabs", "value"),
     Input("date-range", "start_date"),
     Input("date-range", "end_date"),
     Input("budget-kwh", "value"),
     Input("query-date", "date"),
     Input("short-term-horizon", "value"),
     Input("predict-timestamp", "value")]
)
def render_tab(tab, start_date, end_date, budget_kwh, query_date, horizon, predict_timestamp):
    budget_kwh = float(budget_kwh) if budget_kwh is not None else 250.0
    horizon = int(horizon) if horizon is not None else 60
    start = pd.to_datetime(start_date)
    end = pd.to_datetime(end_date) + pd.Timedelta(days=1) - pd.Timedelta(minutes=1)
    dff = df.loc[start:end]

    summary = daily_summary(dff)
    budget = remaining_budget(summary["consumed_today_kWh"], budget_kwh)

    selected_date = pd.to_datetime(query_date).normalize() if query_date else df.index.max().normalize()
    selected_range_end = selected_date + pd.Timedelta(days=1) - pd.Timedelta(minutes=2)
    selected_df = df.loc[selected_date:selected_range_end]
    selected_cost = daily_summary(selected_df) if len(selected_df) else None

    forecast_series = None
    short_preds = []
    short_avg = 0.0
    forecast_avg = 0.0
    forecast_peak = 0.0
    if MODEL_BUNDLE is not None:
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
        steps = int(24*60/2)
        next_time = hist.index[-1]
        for _ in range(steps):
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
        short_steps = max(1, int(horizon / 2))
        short_preds = preds[:short_steps]
        short_avg = sum(short_preds) / len(short_preds)
        forecast_avg = float(forecast_series.mean())
        forecast_peak = float(forecast_series.max())

    predicted_value = None
    predicted_message = "Enter a timestamp to predict power consumption."
    if MODEL_BUNDLE is not None and predict_timestamp:
        try:
            target_ts = pd.to_datetime(predict_timestamp)
            history = df.loc[df.index < target_ts].tail(200)
            if len(history) >= 1:
                feat = create_features_for_single(target_ts, history)
                predicted_value = float(MODEL_BUNDLE["model"].predict([feat])[0])
                predicted_message = f"Predicted consumption at {target_ts}: {predicted_value:.2f} kW"
            else:
                predicted_message = "Not enough history before the requested timestamp."
        except Exception:
            predicted_message = "Invalid timestamp format. Use YYYY-MM-DD HH:MM."

    summary_cards = html.Div([
        html.Div([
            html.Div("Today consumed (kWh)", style={"color":TEXT_MUTED,"font-size":"12px"}),
            html.H3(f"{summary['consumed_today_kWh']:.2f}")
        ], style={"background":CARD_BG,"padding":"12px","border-radius":"8px","min-width":"180px","margin-right":"12px"}),
        html.Div([
            html.Div("Budget remaining (kWh)", style={"color":TEXT_MUTED,"font-size":"12px"}),
            html.H3(f"{budget['remaining_kWh']:.2f}")
        ], style={"background":CARD_BG,"padding":"12px","border-radius":"8px","min-width":"180px","margin-right":"12px"}),
        html.Div([
            html.Div("Budget used", style={"color":TEXT_MUTED,"font-size":"12px"}),
            html.H3(f"{budget['pct_used']:.1f}%")
        ], style={"background":CARD_BG,"padding":"12px","border-radius":"8px","min-width":"160px","margin-right":"12px"}),
        html.Div([
            html.Div(f"{selected_date.date()} consumption", style={"color":TEXT_MUTED,"font-size":"12px"}),
            html.H3(f"{selected_cost['consumed_today_kWh']:.2f}" if selected_cost else "No data")
        ], style={"background":CARD_BG,"padding":"12px","border-radius":"8px","min-width":"200px"})
    ], style={"display":"flex","flex-wrap":"wrap","gap":"12px","margin-bottom":"20px"})

    if tab == "overview":
        fig = go.Figure()
        fig.add_trace(create_time_series_trace(dff.index, dff["power_consumed_kW"], "Consumed", color=PRIMARY))
        fig.add_trace(create_time_series_trace(dff.index, dff["power_exported_kW"], "Exported", color="#00b894"))
        fig.update_layout(margin=dict(l=8,r=8,t=34,b=8), plot_bgcolor="white")
        return summary_cards, dcc.Graph(figure=fig, config={"displayModeBar":False})

    if tab == "forecast":
        if MODEL_BUNDLE is None:
            return summary_cards, html.Div("Model not loaded.", style={"color":"#c0392b"})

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
        for _ in range(steps):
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
        short_steps = max(1, int(horizon / 2))
        short_preds = preds[:short_steps]
        short_times = idxs[:short_steps]
        short_avg = sum(short_preds) / len(short_preds)

        short_term_cards = html.Div([
            html.Div([
                html.Div(f"Next {horizon} min avg", style={"color":TEXT_MUTED,"font-size":"12px"}),
                html.H3(f"{short_avg:.2f} kW")
            ], style={"background":CARD_BG,"padding":"12px","border-radius":"8px","min-width":"200px","margin-right":"12px"}),
            html.Div([
                html.Div("Short-term peak", style={"color":TEXT_MUTED,"font-size":"12px"}),
                html.H3(f"{max(short_preds):.2f} kW")
            ], style={"background":CARD_BG,"padding":"12px","border-radius":"8px","min-width":"200px"})
        ], style={"display":"flex","flex-wrap":"wrap","gap":"12px","margin-bottom":"16px"})

        recent = df.tail(720)
        fig = go.Figure()
        fig.add_trace(create_time_series_trace(recent.index, recent["power_consumed_kW"], "Recent Actual", color="#44546a"))
        fig.add_trace(create_time_series_trace(forecast_series.index, forecast_series.values, "Forecast (24h)", color=PRIMARY, width=3))
        fig.update_layout(margin=dict(l=8,r=8,t=34,b=8), plot_bgcolor="white")
        return summary_cards, html.Div([short_term_cards, dcc.Graph(figure=fig, config={"displayModeBar":False})])

    if tab == "report":
        report_panel = html.Div([
            html.H3("Budget + Forecast Report", style={"margin-bottom":"10px"}),
            html.Div([
                html.Div([html.Strong("Daily budget:"), f" {budget_kwh:.1f} kWh"]),
                html.Div([html.Strong("Consumed today:"), f" {summary['consumed_today_kWh']:.2f} kWh"]),
                html.Div([html.Strong("Remaining:"), f" {budget['remaining_kWh']:.2f} kWh ({budget['pct_used']:.1f}% used)"]),
                html.Div([html.Strong("Selected date consumption:"), f" {selected_cost['consumed_today_kWh']:.2f} kWh" if selected_cost else "No data for selected date"]),
                html.Div([html.Strong("Short-term horizon:"), f" {horizon} minutes"]),
            ], style={"line-height":"2em","padding":"12px","border":"1px solid #d1d5db","border-radius":"8px","background":CARD_BG}),
            html.Br(),
            html.Div([
                html.H4("Prediction details", style={"margin-bottom":"8px"}),
                html.Div(predicted_message, style={"padding":"12px","border":"1px solid #d1d5db","border-radius":"8px","background":CARD_BG})
            ]),
            html.Br(),
            html.Div([
                html.H4("Short-term forecast summary", style={"margin-bottom":"8px"}),
                    html.Div([html.Strong("Next horizon average:"), f" {short_avg:.2f} kW"], style={"margin-bottom":"4px"}),
                html.Div([html.Strong("Next horizon peak:"), f" {max(short_preds) if short_preds else 0.0:.2f} kW"], style={"margin-bottom":"4px"}),
                html.Div([html.Strong("24h forecast average:"), f" {forecast_avg:.2f} kW"], style={"margin-bottom":"4px"}),
                html.Div([html.Strong("24h forecast peak:"), f" {forecast_peak:.2f} kW"], style={"margin-bottom":"4px"})
            ], style={"padding":"12px","border":"1px solid #d1d5db","border-radius":"8px","background":CARD_BG})
        ], style={"max-width":"900px"})
        return summary_cards, report_panel

    if tab == "anomalies":
        if MODEL_BUNDLE is None or ANOM_BUNDLE is None:
            return summary_cards, html.Div("Missing model(s).", style={"color":"#c0392b"})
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
        return summary_cards, dcc.Graph(figure=fig, config={"displayModeBar":False})

    return summary_cards, html.Div("Unknown tab")


if __name__ == "__main__":
    app.run(debug=True, port=8050)
