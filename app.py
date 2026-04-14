# app.py
from __future__ import annotations

import importlib
from datetime import date, timedelta
from math import sqrt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

TRADING_DAYS_PER_YEAR = 252
MIN_YEARS_REQUIRED = 2
BENCHMARK_TICKER = "^GSPC"


st.set_page_config(page_title="Portfolio Builder", layout="wide")
st.title("Interactive Equity Portfolio Analysis")


def parse_tickers(raw_text: str) -> list[str]:
    """Parse comma-separated tickers into a unique, uppercase list."""
    seen: set[str] = set()
    parsed: list[str] = []
    for token in raw_text.replace("\n", ",").split(","):
        ticker = token.strip().upper()
        if ticker and ticker not in seen:
            seen.add(ticker)
            parsed.append(ticker)
    return parsed


@st.cache_data(show_spinner="Downloading market data...", ttl=3600)
def download_price_series(
    tickers: tuple[str, ...],
    start_date: date,
    end_date: date,
) -> dict[str, pd.Series]:
    """Download adjusted close series for each ticker and return only valid series."""
    price_data: dict[str, pd.Series] = {}

    for ticker in tickers:
        df = yf.download(
            ticker,
            start=start_date,
            end=end_date + timedelta(days=1),
            progress=False,
            auto_adjust=False,
            threads=False,
        )

        if df.empty:
            continue

        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)

        if "Adj Close" in df.columns:
            series = df["Adj Close"].copy()
        elif "Close" in df.columns:
            series = df["Close"].copy()
        else:
            continue

        series = series.dropna()
        if series.empty:
            continue

        series.name = ticker
        price_data[ticker] = series

    return price_data


@st.cache_data(show_spinner=False)
def compute_daily_returns(price_df: pd.DataFrame) -> pd.DataFrame:
    """Compute daily arithmetic returns from aligned prices."""
    return price_df.pct_change().dropna(how="all")


@st.cache_data(show_spinner=False)
def compute_summary_statistics(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Create annualized and distributional statistics for each series."""
    summary = pd.DataFrame(
        {
            "Annualized Mean Return": returns_df.mean() * TRADING_DAYS_PER_YEAR,
            "Annualized Volatility": returns_df.std() * sqrt(TRADING_DAYS_PER_YEAR),
            "Skewness": returns_df.skew(),
            "Kurtosis": returns_df.kurt(),
            "Min Daily Return": returns_df.min(),
            "Max Daily Return": returns_df.max(),
        }
    )
    return summary.sort_index()


@st.cache_data(show_spinner=False)
def compute_wealth_index(price_df: pd.DataFrame, starting_wealth: float = 10_000.0) -> pd.DataFrame:
    """Convert prices into a cumulative wealth index from a starting capital amount."""
    return (price_df / price_df.iloc[0]) * starting_wealth


@st.cache_data(show_spinner=False)
def compute_qq_data(series: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """Generate theoretical and observed quantiles for a Q-Q comparison."""
    ordered = series.dropna().values
    scipy_stats = importlib.import_module("scipy.stats")
    qq = scipy_stats.probplot(ordered, dist="norm", fit=False)
    return np.asarray(qq[0]), np.asarray(qq[1])


@st.cache_data(show_spinner=False)
def compute_rolling_annualized_volatility(
    returns_df: pd.DataFrame,
    window: int,
) -> pd.DataFrame:
    """Compute rolling annualized volatility from daily returns."""
    return returns_df.rolling(window=window).std() * sqrt(TRADING_DAYS_PER_YEAR)


@st.cache_data(show_spinner=False)
def compute_drawdown_series(price_series: pd.Series) -> pd.Series:
    """Compute percentage drawdown relative to the running peak."""
    running_peak = price_series.cummax()
    return (price_series / running_peak) - 1.0


@st.cache_data(show_spinner=False)
def compute_risk_adjusted_metrics(
    returns_df: pd.DataFrame,
    annual_risk_free_rate: float,
) -> pd.DataFrame:
    """Compute annualized Sharpe and Sortino ratios for each return series."""
    daily_rf = (1.0 + annual_risk_free_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess_returns = returns_df - daily_rf

    sharpe_denom = returns_df.std()
    sharpe = (excess_returns.mean() / sharpe_denom) * sqrt(TRADING_DAYS_PER_YEAR)

    downside = excess_returns.where(excess_returns < 0.0, other=0.0)
    downside_dev = np.sqrt((downside.pow(2).mean()))
    sortino = (excess_returns.mean() / downside_dev) * sqrt(TRADING_DAYS_PER_YEAR)

    metrics = pd.DataFrame(
        {
            "Sharpe Ratio": sharpe,
            "Sortino Ratio": sortino,
        }
    )
    return metrics.replace([np.inf, -np.inf], np.nan).sort_index()


@st.cache_data(show_spinner=False)
def compute_correlation_matrix(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise correlation matrix of daily returns."""
    return returns_df.corr()


@st.cache_data(show_spinner=False)
def compute_covariance_matrix(returns_df: pd.DataFrame) -> pd.DataFrame:
    """Compute pairwise covariance matrix of daily returns."""
    return returns_df.cov()


@st.cache_data(show_spinner=False)
def compute_rolling_correlation(
    returns_df: pd.DataFrame,
    ticker_a: str,
    ticker_b: str,
    window: int,
) -> pd.Series:
    """Compute rolling correlation between two return series."""
    return returns_df[ticker_a].rolling(window=window).corr(returns_df[ticker_b])


@st.cache_data(show_spinner=False)
def compute_max_drawdown_from_returns(returns_series: pd.Series) -> float:
    """Compute max drawdown from a daily return series."""
    wealth = (1.0 + returns_series).cumprod()
    drawdown = wealth / wealth.cummax() - 1.0
    return float(drawdown.min())


@st.cache_data(show_spinner=False)
def compute_performance_metrics(returns_series: pd.Series, annual_risk_free_rate: float) -> dict[str, float]:
    """Compute annualized return, volatility, Sharpe, Sortino, and max drawdown."""
    clean = returns_series.dropna()
    if clean.empty:
        return {
            "Annualized Return": np.nan,
            "Annualized Volatility": np.nan,
            "Sharpe Ratio": np.nan,
            "Sortino Ratio": np.nan,
            "Maximum Drawdown": np.nan,
        }

    n_obs = len(clean)
    ann_return = float((1.0 + clean).prod() ** (TRADING_DAYS_PER_YEAR / n_obs) - 1.0)
    ann_vol = float(clean.std() * sqrt(TRADING_DAYS_PER_YEAR))
    daily_rf = (1.0 + annual_risk_free_rate) ** (1.0 / TRADING_DAYS_PER_YEAR) - 1.0
    excess = clean - daily_rf
    downside = excess.where(excess < 0.0, other=0.0)
    downside_dev = float(np.sqrt(downside.pow(2).mean()) * sqrt(TRADING_DAYS_PER_YEAR))
    sharpe = (ann_return - annual_risk_free_rate) / ann_vol if ann_vol > 0 else np.nan
    sortino = (ann_return - annual_risk_free_rate) / downside_dev if downside_dev > 0 else np.nan

    return {
        "Annualized Return": ann_return,
        "Annualized Volatility": ann_vol,
        "Sharpe Ratio": float(sharpe) if pd.notna(sharpe) else np.nan,
        "Sortino Ratio": float(sortino) if pd.notna(sortino) else np.nan,
        "Maximum Drawdown": compute_max_drawdown_from_returns(clean),
    }


@st.cache_data(show_spinner=False)
def compute_portfolio_returns(returns_df: pd.DataFrame, weights: tuple[float, ...]) -> pd.Series:
    """Compute daily portfolio returns given asset returns and weights."""
    w = np.array(weights, dtype=float)
    out = returns_df.mul(w, axis=1).sum(axis=1)
    out.name = "Portfolio"
    return out


@st.cache_data(show_spinner=False)
def optimize_min_variance_weights(returns_df: pd.DataFrame) -> np.ndarray:
    """Find global minimum variance weights under long-only constraints."""
    scipy_optimize = importlib.import_module("scipy.optimize")
    cov = returns_df.cov().values * TRADING_DAYS_PER_YEAR
    n_assets = cov.shape[0]
    x0 = np.full(n_assets, 1.0 / n_assets)
    bounds = [(0.0, 1.0)] * n_assets
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def objective(w: np.ndarray) -> float:
        return float(w @ cov @ w)

    result = scipy_optimize.minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    if not result.success:
        raise RuntimeError(f"GMV optimization failed: {result.message}")
    return result.x


@st.cache_data(show_spinner=False)
def optimize_tangency_weights(returns_df: pd.DataFrame, annual_risk_free_rate: float) -> np.ndarray:
    """Find tangency (max-Sharpe) weights under long-only constraints."""
    scipy_optimize = importlib.import_module("scipy.optimize")
    mu = returns_df.mean().values * TRADING_DAYS_PER_YEAR
    cov = returns_df.cov().values * TRADING_DAYS_PER_YEAR
    n_assets = len(mu)
    x0 = np.full(n_assets, 1.0 / n_assets)
    bounds = [(0.0, 1.0)] * n_assets
    constraints = [{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}]

    def objective(w: np.ndarray) -> float:
        vol = float(np.sqrt(w @ cov @ w))
        if vol <= 0:
            return 1e6
        return -((float(w @ mu) - annual_risk_free_rate) / vol)

    result = scipy_optimize.minimize(
        objective,
        x0,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )
    if not result.success:
        raise RuntimeError(f"Tangency optimization failed: {result.message}")
    return result.x


@st.cache_data(show_spinner=False)
def compute_risk_contribution(returns_df: pd.DataFrame, weights: tuple[float, ...]) -> pd.Series:
    """Compute percentage risk contribution for each asset in the portfolio."""
    cov = returns_df.cov().values * TRADING_DAYS_PER_YEAR
    w = np.array(weights, dtype=float)
    marginal = cov @ w
    portfolio_variance = float(w @ cov @ w)
    if portfolio_variance <= 0:
        prc = np.full_like(w, np.nan)
    else:
        prc = w * marginal / portfolio_variance
    return pd.Series(prc, index=returns_df.columns, name="PRC")


@st.cache_data(show_spinner=False)
def compute_efficient_frontier(returns_df: pd.DataFrame, points: int = 40) -> pd.DataFrame:
    """Generate efficient frontier points in annual return-volatility space."""
    scipy_optimize = importlib.import_module("scipy.optimize")
    mu = returns_df.mean().values * TRADING_DAYS_PER_YEAR
    cov = returns_df.cov().values * TRADING_DAYS_PER_YEAR
    n_assets = len(mu)
    bounds = [(0.0, 1.0)] * n_assets
    x0 = np.full(n_assets, 1.0 / n_assets)
    targets = np.linspace(float(mu.min()), float(mu.max()), points)
    frontier_points: list[dict[str, float]] = []

    def vol(w: np.ndarray) -> float:
        return float(np.sqrt(w @ cov @ w))

    for target in targets:
        constraints = [
            {"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
            {"type": "eq", "fun": lambda w, t=target: float(w @ mu) - t},
        ]
        result = scipy_optimize.minimize(
            vol,
            x0,
            method="SLSQP",
            bounds=bounds,
            constraints=constraints,
        )
        if result.success:
            frontier_points.append(
                {
                    "Annualized Volatility": float(result.fun),
                    "Annualized Return": target,
                }
            )

    if not frontier_points:
        return pd.DataFrame(columns=["Annualized Volatility", "Annualized Return"])
    return pd.DataFrame(frontier_points).drop_duplicates().sort_values("Annualized Volatility")


def build_lookback_windows(returns_df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Build constrained lookback windows for optimization input estimation."""
    if returns_df.empty:
        return {"Full Sample": returns_df}

    end_date = returns_df.index.max()
    available_days = int((end_date - returns_df.index.min()).days)
    candidates = [
        ("Trailing 6 Months", 182),
        ("Trailing 1 Year", 365),
        ("Trailing 3 Years", 365 * 3),
        ("Trailing 5 Years", 365 * 5),
    ]

    windows: dict[str, pd.DataFrame] = {}
    min_rows = max(20, returns_df.shape[1] + 10)
    for label, days in candidates:
        if available_days >= days:
            cutoff = end_date - pd.Timedelta(days=days)
            window_df = returns_df.loc[returns_df.index >= cutoff]
            if len(window_df) >= min_rows:
                windows[label] = window_df

    windows["Full Sample"] = returns_df
    return windows


def select_chart_start_date(
    index: pd.Index,
    label: str,
    key: str,
    preferred_start: date | None = None,
) -> pd.Timestamp:
    """Render a date selector bounded to chart data and return selected timestamp."""
    min_date = index.min().date()
    max_date = index.max().date()
    default_date = min_date
    if preferred_start is not None:
        default_date = max(min_date, min(preferred_start, max_date))

    start = st.date_input(
        label,
        value=default_date,
        min_value=min_date,
        max_value=max_date,
        key=key,
    )
    return pd.Timestamp(start)


st.sidebar.header("Portfolio Inputs")
ticker_text = st.sidebar.text_area(
    "Tickers (comma separated, 3 to 10)",
    value="AAPL, MSFT, NVDA",
    help="Example: AAPL, MSFT, NVDA, AMZN",
)

default_start = date.today() - timedelta(days=365 * 3)
start_date = st.sidebar.date_input(
    "Start Date",
    value=default_start,
    min_value=date(1970, 1, 1),
)
end_date = st.sidebar.date_input(
    "End Date",
    value=date.today(),
    min_value=date(1970, 1, 1),
)

risk_free_rate_pct = st.sidebar.number_input(
    "Annual Risk-Free Rate (%)",
    min_value=0.0,
    max_value=20.0,
    value=2.0,
    step=0.1,
    help="Used later for Sharpe and Sortino calculations.",
)
risk_free_rate_decimal = risk_free_rate_pct / 100.0

portfolio_tickers = parse_tickers(ticker_text)
benchmark_tickers = tuple(portfolio_tickers + [BENCHMARK_TICKER])

date_range_days = (end_date - start_date).days
minimum_days = 365 * MIN_YEARS_REQUIRED

input_errors: list[str] = []
if start_date >= end_date:
    input_errors.append("Start date must be before end date.")
if date_range_days < minimum_days:
    input_errors.append("Date range must be at least 2 years.")
if len(portfolio_tickers) < 3 or len(portfolio_tickers) > 10:
    input_errors.append("Provide between 3 and 10 unique ticker symbols.")


tab_prices, tab_returns, tab_benchmark, tab_portfolio, tab_about = st.tabs(
    [
        "1) Price Explorer",
        "2) Return & Correlation",
        "3) Risk & Benchmark",
        "4) Portfolio Construction",
        "5) About & Methodology",
    ]
)

with tab_about:
    st.subheader("About This App")
    st.markdown(
        "This app analyzes user-selected equities using daily simple returns and compares results "
        "against the S&P 500 benchmark (^GSPC)."
    )

    st.subheader("Methodology")
    st.markdown(
        "- Data source: Yahoo Finance via yfinance (adjusted close preferred).\n"
        "- Return convention: daily simple returns $r_t = P_t / P_{t-1} - 1$.\n"
        "- Annualization: 252 trading days per year for mean/volatility scaling.\n"
        "- Risk-free rate: user-provided annualized input, converted to daily when needed.\n"
        "- Optimization: SciPy SLSQP with no-short-selling constraints (weights in [0, 1], sum to 1)."
    )

    st.subheader("Key Assumptions and Caveats")
    st.markdown(
        "- Historical estimates may be unstable; optimized weights can change materially across windows.\n"
        "- Benchmark is used for comparison only and is not included as an optimization asset.\n"
        "- Results are educational and not investment advice."
    )

aligned_prices: pd.DataFrame | None = None
portfolio_prices: pd.DataFrame | None = None
benchmark_prices: pd.Series | None = None

if input_errors:
    with tab_prices:
        st.error("Please fix the following before continuing:")
        for msg in input_errors:
            st.write(f"- {msg}")
    with tab_returns:
        st.info("Waiting for valid input settings.")
    with tab_benchmark:
        st.info("Waiting for valid input settings.")
    with tab_portfolio:
        st.info("Waiting for valid input settings.")
else:
    try:
        with st.spinner("Downloading and aligning market data..."):
            downloaded = download_price_series(benchmark_tickers, start_date, end_date)
    except Exception as exc:
        with tab_prices:
            st.error(f"Data download failed: {exc}")
        with tab_returns:
            st.info("No data to display.")
        with tab_benchmark:
            st.info("No data to display.")
        with tab_portfolio:
            st.info("No data to display.")
        st.stop()

    failed_downloads = [ticker for ticker in benchmark_tickers if ticker not in downloaded]
    failed_portfolio = [t for t in portfolio_tickers if t in failed_downloads]

    if failed_portfolio:
        with tab_prices:
            st.error(
                "These ticker(s) failed to download or had insufficient data: "
                + ", ".join(failed_portfolio)
            )
            st.write("Please correct/remove them and try again.")
        with tab_returns:
            st.info("No data to display.")
        with tab_benchmark:
            st.info("No data to display.")
        with tab_portfolio:
            st.info("No data to display.")
        st.stop()

    benchmark_missing = BENCHMARK_TICKER not in downloaded
    if benchmark_missing:
        with tab_prices:
            st.warning("Benchmark (^GSPC) could not be loaded. Portfolio analysis still works.")

    df_raw = pd.concat(downloaded, axis=1).sort_index()
    first_last = {
        ticker: (series.index.min().date(), series.index.max().date())
        for ticker, series in downloaded.items()
    }
    overlap_start = max(pair[0] for pair in first_last.values())
    overlap_end = min(pair[1] for pair in first_last.values())

    if overlap_start >= overlap_end:
        with tab_prices:
            st.error("No overlapping date range exists across selected assets.")
        with tab_returns:
            st.info("No data to display.")
        with tab_benchmark:
            st.info("No data to display.")
        with tab_portfolio:
            st.info("No data to display.")
        st.stop()

    aligned_prices = df_raw.loc[str(overlap_start) : str(overlap_end)].copy()
    rows_before_drop = len(aligned_prices)
    aligned_prices = aligned_prices.dropna(how="any")
    dropped_rows = rows_before_drop - len(aligned_prices)

    if aligned_prices.empty:
        with tab_prices:
            st.error("No aligned data remains after removing missing values.")
        with tab_returns:
            st.info("No data to display.")
        with tab_benchmark:
            st.info("No data to display.")
        with tab_portfolio:
            st.info("No data to display.")
        st.stop()

    columns_to_keep = [t for t in portfolio_tickers if t in aligned_prices.columns]
    if len(columns_to_keep) < 3:
        with tab_prices:
            st.error("Fewer than 3 valid portfolio tickers remain after alignment.")
        with tab_returns:
            st.info("No data to display.")
        with tab_benchmark:
            st.info("No data to display.")
        with tab_portfolio:
            st.info("No data to display.")
        st.stop()

    portfolio_prices = aligned_prices[columns_to_keep].copy()
    benchmark_prices = (
        aligned_prices[BENCHMARK_TICKER].copy()
        if BENCHMARK_TICKER in aligned_prices.columns
        else None
    )

    with tab_prices:
        if dropped_rows > 0:
            st.warning(
                f"Dropped {dropped_rows} row(s) with missing values after overlap alignment."
            )

if portfolio_prices is not None:
    with tab_prices:
        st.subheader("Cumulative Wealth Index ($10,000 Start)")
        wealth_sources = portfolio_prices.copy()
        if benchmark_prices is not None:
            wealth_sources[BENCHMARK_TICKER] = benchmark_prices

        series_options = wealth_sources.columns.tolist()
        selected_series = st.multiselect(
            "Select series to display",
            options=series_options,
            default=series_options,
        )

        if not selected_series:
            st.info("Select at least one series to view the cumulative wealth index chart.")
        else:
            wealth_index = compute_wealth_index(wealth_sources[selected_series])
            wealth_start = select_chart_start_date(
                wealth_index.index,
                "Cumulative wealth chart start date",
                "wealth_chart_start_date",
                start_date,
            )
            wealth_index = wealth_index.loc[wealth_index.index >= wealth_start]

            if wealth_index.empty:
                st.warning("No data is available for the selected cumulative wealth chart start date.")
            else:
                fig = go.Figure()
                for ticker in wealth_index.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=wealth_index.index,
                            y=wealth_index[ticker],
                            mode="lines",
                            name=ticker,
                        )
                    )
                fig.update_layout(
                    template="plotly_white",
                    height=440,
                    title="Cumulative Wealth Index: Growth of $10,000",
                    yaxis_title="Portfolio Value (USD)",
                    xaxis_title="Date",
                )
                st.plotly_chart(fig, width="stretch")

        st.subheader("Normalized Portfolio Price Paths")
        normalized = portfolio_prices / portfolio_prices.iloc[0]
        normalized_start = select_chart_start_date(
            normalized.index,
            "Normalized price chart start date",
            "normalized_chart_start_date",
            start_date,
        )
        normalized = normalized.loc[normalized.index >= normalized_start]
        if normalized.empty:
            st.warning("No data is available for the selected normalized price chart start date.")
        else:
            fig = go.Figure()
            for ticker in normalized.columns:
                fig.add_trace(
                    go.Scatter(x=normalized.index, y=normalized[ticker], mode="lines", name=ticker)
                )
            fig.update_layout(
                template="plotly_white",
                height=420,
                title="Normalized Portfolio Price Paths",
                xaxis_title="Date",
                yaxis_title="Growth of $1",
            )
            st.plotly_chart(fig, width="stretch")

    with tab_returns:
        st.subheader("Summary Statistics")
        stats_sources = portfolio_prices.copy()
        if benchmark_prices is not None:
            stats_sources[BENCHMARK_TICKER] = benchmark_prices

        returns = compute_daily_returns(stats_sources)
        summary_stats = compute_summary_statistics(returns)

        percent_columns = [
            "Annualized Mean Return",
            "Annualized Volatility",
            "Min Daily Return",
            "Max Daily Return",
        ]
        display_summary = summary_stats.copy()
        for col in percent_columns:
            display_summary[col] = display_summary[col].map(lambda x: f"{x:.2%}")
        display_summary["Skewness"] = display_summary["Skewness"].map(lambda x: f"{x:.4f}")
        display_summary["Kurtosis"] = display_summary["Kurtosis"].map(lambda x: f"{x:.4f}")

        st.dataframe(display_summary, use_container_width=True)

        st.subheader("Distribution Diagnostics")
        selected_stock = st.selectbox(
            "Select stock",
            options=portfolio_prices.columns.tolist(),
        )
        view_mode = st.radio(
            "View",
            options=["Histogram + Normal Fit", "Q-Q Plot"],
            horizontal=True,
        )

        selected_returns = returns[selected_stock].dropna()
        if selected_returns.empty:
            st.warning("No return observations are available for the selected stock.")
        elif view_mode == "Histogram + Normal Fit":
            x_min = float(selected_returns.min())
            x_max = float(selected_returns.max())
            x_grid = np.linspace(x_min, x_max, 300)
            mu = float(selected_returns.mean())
            sigma = float(selected_returns.std())

            fig = go.Figure()
            fig.add_trace(
                go.Histogram(
                    x=selected_returns,
                    nbinsx=60,
                    histnorm="probability density",
                    name="Daily Returns",
                    opacity=0.65,
                )
            )
            if sigma > 0:
                z = (x_grid - mu) / sigma
                fitted_pdf = np.exp(-0.5 * z**2) / (sigma * np.sqrt(2 * np.pi))
                fig.add_trace(
                    go.Scatter(
                        x=x_grid,
                        y=fitted_pdf,
                        mode="lines",
                        name="Fitted Normal",
                        line=dict(width=2),
                    )
                )
            fig.update_layout(
                template="plotly_white",
                height=440,
                title=f"{selected_stock}: Daily Return Distribution vs Fitted Normal",
                xaxis_title="Daily Return",
                yaxis_title="Density",
                barmode="overlay",
            )
            st.plotly_chart(fig, width="stretch")
        else:
            theoretical_q, observed_q = compute_qq_data(selected_returns)
            min_q = min(theoretical_q.min(), observed_q.min())
            max_q = max(theoretical_q.max(), observed_q.max())

            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=theoretical_q,
                    y=observed_q,
                    mode="markers",
                    name="Empirical Quantiles",
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=[min_q, max_q],
                    y=[min_q, max_q],
                    mode="lines",
                    name="45° Line",
                    line=dict(dash="dash"),
                )
            )
            fig.update_layout(
                template="plotly_white",
                height=440,
                title=f"{selected_stock}: Q-Q Plot vs Theoretical Normal",
                xaxis_title="Theoretical Normal Quantiles",
                yaxis_title="Observed Return Quantiles",
            )
            st.plotly_chart(fig, width="stretch")

        st.divider()
        st.subheader("Correlation and Covariance Analysis")

        portfolio_returns = compute_daily_returns(portfolio_prices)
        corr_matrix = compute_correlation_matrix(portfolio_returns)

        st.markdown("Correlation Heatmap")
        corr_labels = np.vectorize(lambda x: f"{x:.2f}")(corr_matrix.values)
        fig = go.Figure(
            data=
            [
                go.Heatmap(
                    z=corr_matrix.values,
                    x=corr_matrix.columns.tolist(),
                    y=corr_matrix.index.tolist(),
                    colorscale="RdBu",
                    zmin=-1.0,
                    zmax=1.0,
                    zmid=0.0,
                    text=corr_labels,
                    texttemplate="%{text}",
                    hovertemplate="%{y} vs %{x}<br>Corr: %{z:.4f}<extra></extra>",
                )
            ]
        )
        fig.update_layout(
            template="plotly_white",
            height=500,
            title="Correlation Heatmap of Daily Returns",
            xaxis_title="Ticker",
            yaxis_title="Ticker",
        )
        st.plotly_chart(fig, width="stretch")

        st.markdown("Rolling Correlation")
        col_a, col_b, col_w = st.columns([1.2, 1.2, 1.0])
        rolling_a = col_a.selectbox(
            "Stock A",
            options=portfolio_returns.columns.tolist(),
            index=0,
            key="rolling_corr_a",
        )
        rolling_b_default = 1 if len(portfolio_returns.columns) > 1 else 0
        rolling_b = col_b.selectbox(
            "Stock B",
            options=portfolio_returns.columns.tolist(),
            index=rolling_b_default,
            key="rolling_corr_b",
        )
        rolling_window = col_w.select_slider(
            "Window",
            options=[30, 60, 90, 120],
            value=60,
            key="rolling_corr_window",
        )

        if rolling_a == rolling_b:
            st.warning("Select two different stocks to compute rolling correlation.")
        else:
            rolling_corr = compute_rolling_correlation(
                portfolio_returns,
                rolling_a,
                rolling_b,
                rolling_window,
            )
            rolling_corr_start = select_chart_start_date(
                rolling_corr.index,
                "Rolling correlation chart start date",
                "rolling_corr_chart_start_date",
                start_date,
            )
            rolling_corr = rolling_corr.loc[rolling_corr.index >= rolling_corr_start]
            if rolling_corr.dropna().empty:
                st.warning("No rolling correlation data is available for the selected start date.")
            else:
                fig = go.Figure()
                fig.add_trace(
                    go.Scatter(
                        x=rolling_corr.index,
                        y=rolling_corr,
                        mode="lines",
                        name=f"{rolling_a} vs {rolling_b}",
                    )
                )
                fig.add_hline(y=0.0, line_dash="dash", line_width=1)
                fig.update_layout(
                    template="plotly_white",
                    height=380,
                    title=f"Rolling Correlation: {rolling_a} vs {rolling_b}",
                    xaxis_title="Date",
                    yaxis_title="Rolling Correlation",
                )
                st.plotly_chart(fig, width="stretch")

        with st.expander("Covariance Matrix (Daily Returns)"):
            cov_matrix = compute_covariance_matrix(portfolio_returns)
            st.dataframe(cov_matrix.style.format("{:.8f}"), use_container_width=True)

    with tab_benchmark:
        st.subheader("Benchmark Comparison")
        if benchmark_prices is None:
            st.info("Benchmark data is unavailable for this selection.")
        else:
            portfolio_index = (portfolio_prices.mean(axis=1) / portfolio_prices.mean(axis=1).iloc[0])
            benchmark_index = benchmark_prices / benchmark_prices.iloc[0]
            benchmark_view = pd.concat(
                {
                    "Simple Equal-Weight Portfolio": portfolio_index,
                    "S&P 500 (^GSPC)": benchmark_index,
                },
                axis=1,
            )
            benchmark_start = select_chart_start_date(
                benchmark_view.index,
                "Benchmark comparison chart start date",
                "benchmark_chart_start_date",
                start_date,
            )
            benchmark_view = benchmark_view.loc[benchmark_view.index >= benchmark_start]
            if benchmark_view.empty:
                st.warning("No benchmark comparison data is available for the selected start date.")
            else:
                fig = go.Figure()
                for col in benchmark_view.columns:
                    fig.add_trace(
                        go.Scatter(
                            x=benchmark_view.index,
                            y=benchmark_view[col],
                            mode="lines",
                            name=col,
                        )
                    )
                fig.update_layout(
                    template="plotly_white",
                    height=420,
                    title="Simple Equal-Weight Portfolio vs S&P 500 Benchmark",
                    xaxis_title="Date",
                    yaxis_title="Growth of $1",
                )
                st.plotly_chart(fig, width="stretch")

        st.divider()
        st.subheader("Risk Analysis")

        stock_returns = compute_daily_returns(portfolio_prices)
        risk_sources = portfolio_prices.copy()
        if benchmark_prices is not None:
            risk_sources[BENCHMARK_TICKER] = benchmark_prices
        risk_returns = compute_daily_returns(risk_sources)

        vol_window = st.select_slider(
            "Rolling volatility window (trading days)",
            options=[30, 60, 90, 120],
            value=60,
        )
        rolling_vol = compute_rolling_annualized_volatility(stock_returns, vol_window)
        rolling_vol_start = select_chart_start_date(
            rolling_vol.index,
            "Rolling volatility chart start date",
            "rolling_vol_chart_start_date",
            start_date,
        )
        rolling_vol = rolling_vol.loc[rolling_vol.index >= rolling_vol_start]

        st.markdown("Rolling Annualized Volatility")
        if rolling_vol.dropna(how="all").empty:
            st.warning("No rolling volatility data is available for the selected start date.")
        else:
            fig = go.Figure()
            for ticker in rolling_vol.columns:
                fig.add_trace(
                    go.Scatter(
                        x=rolling_vol.index,
                        y=rolling_vol[ticker],
                        mode="lines",
                        name=ticker,
                    )
                )
            fig.update_layout(
                template="plotly_white",
                height=420,
                title=f"Rolling Annualized Volatility ({vol_window}-Day Window)",
                xaxis_title="Date",
                yaxis_title="Annualized Volatility",
            )
            st.plotly_chart(fig, width="stretch")

        st.markdown("Drawdown Analysis")
        drawdown_ticker = st.selectbox(
            "Select stock for drawdown",
            options=portfolio_prices.columns.tolist(),
            key="drawdown_stock",
        )
        drawdown_series = compute_drawdown_series(portfolio_prices[drawdown_ticker])
        drawdown_start = select_chart_start_date(
            drawdown_series.index,
            "Drawdown chart start date",
            "drawdown_chart_start_date",
            start_date,
        )
        drawdown_series = drawdown_series.loc[drawdown_series.index >= drawdown_start]
        if drawdown_series.empty:
            st.warning("No drawdown data is available for the selected start date.")
            max_drawdown = np.nan
        else:
            max_drawdown = float(drawdown_series.min())
        st.metric("Maximum Drawdown", f"{max_drawdown:.2%}")

        if not drawdown_series.empty:
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=drawdown_series.index,
                    y=drawdown_series,
                    mode="lines",
                    name=f"{drawdown_ticker} Drawdown",
                    fill="tozeroy",
                )
            )
            fig.update_layout(
                template="plotly_white",
                height=350,
                title=f"Drawdown Over Time: {drawdown_ticker}",
                xaxis_title="Date",
                yaxis_title="Drawdown",
            )
            st.plotly_chart(fig, width="stretch")

        st.markdown("Risk-Adjusted Metrics")
        risk_metrics = compute_risk_adjusted_metrics(risk_returns, risk_free_rate_decimal)
        display_metrics = risk_metrics.copy()
        display_metrics["Sharpe Ratio"] = display_metrics["Sharpe Ratio"].map(
            lambda x: f"{x:.4f}" if pd.notna(x) else "N/A"
        )
        display_metrics["Sortino Ratio"] = display_metrics["Sortino Ratio"].map(
            lambda x: f"{x:.4f}" if pd.notna(x) else "N/A"
        )
        st.dataframe(display_metrics, use_container_width=True)

    with tab_portfolio:
        st.subheader("Portfolio Construction and Optimization")
        asset_returns = compute_daily_returns(portfolio_prices)
        tickers = asset_returns.columns.tolist()
        n_assets = len(tickers)

        lookback_windows = build_lookback_windows(asset_returns)
        selected_lookback = st.selectbox(
            "Optimization estimation window",
            options=list(lookback_windows.keys()),
            index=len(lookback_windows) - 1,
            help="GMV and tangency weights are estimated from this lookback window.",
        )
        optimization_returns = lookback_windows[selected_lookback]
        st.caption(
            f"Using {selected_lookback} to estimate expected returns and covariance for optimization."
        )

        equal_weights = np.full(n_assets, 1.0 / n_assets)
        eq_returns = compute_portfolio_returns(asset_returns, tuple(equal_weights))
        eq_metrics = compute_performance_metrics(eq_returns, risk_free_rate_decimal)

        st.markdown("Equal-Weight Portfolio (1/N)")
        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Ann. Return", f"{eq_metrics['Annualized Return']:.2%}")
        c2.metric("Ann. Vol", f"{eq_metrics['Annualized Volatility']:.2%}")
        c3.metric("Sharpe", f"{eq_metrics['Sharpe Ratio']:.3f}")
        c4.metric("Sortino", f"{eq_metrics['Sortino Ratio']:.3f}")
        c5.metric("Max Drawdown", f"{eq_metrics['Maximum Drawdown']:.2%}")

        st.divider()
        st.markdown("Optimized Portfolios (No Short Selling)")
        try:
            with st.spinner("Running constrained portfolio optimizations..."):
                gmv_weights = optimize_min_variance_weights(optimization_returns)
                tangency_weights = optimize_tangency_weights(
                    optimization_returns,
                    risk_free_rate_decimal,
                )
        except RuntimeError as exc:
            st.error(str(exc))
            st.stop()

        gmv_returns = compute_portfolio_returns(asset_returns, tuple(gmv_weights))
        tangency_returns = compute_portfolio_returns(asset_returns, tuple(tangency_weights))
        gmv_metrics = compute_performance_metrics(gmv_returns, risk_free_rate_decimal)
        tangency_metrics = compute_performance_metrics(tangency_returns, risk_free_rate_decimal)

        optimized_table = pd.DataFrame(
            [gmv_metrics, tangency_metrics],
            index=["GMV", "Tangency"],
        )
        optimized_fmt = optimized_table.copy()
        for col in ["Annualized Return", "Annualized Volatility", "Maximum Drawdown"]:
            optimized_fmt[col] = optimized_fmt[col].map(lambda x: f"{x:.2%}")
        for col in ["Sharpe Ratio", "Sortino Ratio"]:
            optimized_fmt[col] = optimized_fmt[col].map(lambda x: f"{x:.4f}")
        st.dataframe(optimized_fmt, use_container_width=True)

        with st.expander("Estimation Window Sensitivity", expanded=False):
            st.caption(
                "Mean-variance optimization is highly input-sensitive: changing the lookback window can "
                "change expected returns/covariances and therefore produce very different optimal weights."
            )

            lookback_options = list(lookback_windows.items())

            gmv_sensitivity_rows: list[dict[str, float | str]] = []
            tangency_sensitivity_rows: list[dict[str, float | str]] = []
            weight_chart_rows: list[dict[str, float | str]] = []
            failed_windows: list[str] = []

            with st.spinner("Evaluating sensitivity across estimation windows..."):
                for label, returns_window in lookback_options:
                    try:
                        win_gmv_weights = optimize_min_variance_weights(returns_window)
                        win_tan_weights = optimize_tangency_weights(returns_window, risk_free_rate_decimal)
                    except RuntimeError:
                        failed_windows.append(label)
                        continue

                    win_gmv_returns = compute_portfolio_returns(returns_window, tuple(win_gmv_weights))
                    win_tan_returns = compute_portfolio_returns(returns_window, tuple(win_tan_weights))
                    win_gmv_metrics = compute_performance_metrics(win_gmv_returns, risk_free_rate_decimal)
                    win_tan_metrics = compute_performance_metrics(win_tan_returns, risk_free_rate_decimal)

                    gmv_row: dict[str, float | str] = {
                        "Lookback": label,
                        "Annualized Return": win_gmv_metrics["Annualized Return"],
                        "Annualized Volatility": win_gmv_metrics["Annualized Volatility"],
                    }
                    tan_row: dict[str, float | str] = {
                        "Lookback": label,
                        "Annualized Return": win_tan_metrics["Annualized Return"],
                        "Annualized Volatility": win_tan_metrics["Annualized Volatility"],
                        "Sharpe Ratio": win_tan_metrics["Sharpe Ratio"],
                    }

                    for i, ticker in enumerate(tickers):
                        gmv_row[ticker] = float(win_gmv_weights[i])
                        tan_row[ticker] = float(win_tan_weights[i])
                        weight_chart_rows.append(
                            {
                                "Lookback": label,
                                "Ticker": ticker,
                                "Portfolio": "GMV",
                                "Weight": float(win_gmv_weights[i]),
                            }
                        )
                        weight_chart_rows.append(
                            {
                                "Lookback": label,
                                "Ticker": ticker,
                                "Portfolio": "Tangency",
                                "Weight": float(win_tan_weights[i]),
                            }
                        )

                    gmv_sensitivity_rows.append(gmv_row)
                    tangency_sensitivity_rows.append(tan_row)

            if failed_windows:
                st.warning(
                    "Optimization failed for these lookback window(s): " + ", ".join(failed_windows)
                )

            if gmv_sensitivity_rows and tangency_sensitivity_rows:
                gmv_sensitivity_df = pd.DataFrame(gmv_sensitivity_rows)
                tan_sensitivity_df = pd.DataFrame(tangency_sensitivity_rows)

                gmv_fmt = gmv_sensitivity_df.copy()
                gmv_fmt["Annualized Return"] = gmv_fmt["Annualized Return"].map(lambda x: f"{x:.2%}")
                gmv_fmt["Annualized Volatility"] = gmv_fmt["Annualized Volatility"].map(
                    lambda x: f"{x:.2%}"
                )
                for ticker in tickers:
                    gmv_fmt[ticker] = gmv_fmt[ticker].map(lambda x: f"{x:.2%}")

                tan_fmt = tan_sensitivity_df.copy()
                tan_fmt["Annualized Return"] = tan_fmt["Annualized Return"].map(lambda x: f"{x:.2%}")
                tan_fmt["Annualized Volatility"] = tan_fmt["Annualized Volatility"].map(
                    lambda x: f"{x:.2%}"
                )
                tan_fmt["Sharpe Ratio"] = tan_fmt["Sharpe Ratio"].map(lambda x: f"{x:.4f}")
                for ticker in tickers:
                    tan_fmt[ticker] = tan_fmt[ticker].map(lambda x: f"{x:.2%}")

                st.markdown("GMV Across Lookback Windows")
                st.dataframe(gmv_fmt, use_container_width=True)

                st.markdown("Tangency Across Lookback Windows")
                st.dataframe(tan_fmt, use_container_width=True)

                chart_df = pd.DataFrame(weight_chart_rows)
                chart_portfolio = st.selectbox(
                    "Weight chart portfolio",
                    options=["GMV", "Tangency"],
                    key="sensitivity_weight_portfolio",
                )
                filtered_chart_df = chart_df.loc[chart_df["Portfolio"] == chart_portfolio]
                sens_fig = go.Figure()
                for ticker in tickers:
                    ticker_df = filtered_chart_df.loc[filtered_chart_df["Ticker"] == ticker]
                    sens_fig.add_trace(
                        go.Bar(
                            x=ticker_df["Lookback"],
                            y=ticker_df["Weight"],
                            name=ticker,
                        )
                    )
                sens_fig.update_layout(
                    template="plotly_white",
                    barmode="group",
                    height=420,
                    title=f"{chart_portfolio} Weights Across Estimation Windows",
                    xaxis_title="Estimation Window",
                    yaxis_title="Weight",
                )
                st.plotly_chart(sens_fig, width="stretch")
            else:
                st.info("Not enough usable data windows for sensitivity analysis.")

        with st.expander("Portfolio Weights and Risk Contribution", expanded=False):
            st.markdown("Portfolio Weights")
            weights_df = pd.DataFrame(
                {
                    "Equal Weight": equal_weights,
                    "GMV": gmv_weights,
                    "Tangency": tangency_weights,
                },
                index=tickers,
            )
            fig = go.Figure()
            for col in weights_df.columns:
                fig.add_trace(go.Bar(x=tickers, y=weights_df[col], name=col))
            fig.update_layout(
                template="plotly_white",
                barmode="group",
                height=420,
                title="Portfolio Weights by Construction Method",
                xaxis_title="Asset",
                yaxis_title="Weight",
            )
            st.plotly_chart(fig, width="stretch")

            st.markdown("Risk Contribution (PRC)")
            st.caption(
                "PRC is each asset's fraction of total portfolio variance. A stock can be 10% of weight "
                "but contribute much more risk if it is highly volatile or strongly co-moves with others."
            )
            gmv_prc = compute_risk_contribution(asset_returns, tuple(gmv_weights))
            tangency_prc = compute_risk_contribution(asset_returns, tuple(tangency_weights))
            prc_df = pd.DataFrame(
                {
                    "GMV Weight": gmv_weights,
                    "GMV PRC": gmv_prc,
                    "Tangency Weight": tangency_weights,
                    "Tangency PRC": tangency_prc,
                },
                index=tickers,
            )
            prc_fig = go.Figure()
            prc_fig.add_trace(go.Bar(x=tickers, y=prc_df["GMV PRC"], name="GMV PRC"))
            prc_fig.add_trace(go.Bar(x=tickers, y=prc_df["Tangency PRC"], name="Tangency PRC"))
            prc_fig.update_layout(
                template="plotly_white",
                barmode="group",
                height=420,
                title="Percentage Risk Contribution (PRC)",
                xaxis_title="Asset",
                yaxis_title="Percent Risk Contribution",
            )
            st.plotly_chart(prc_fig, width="stretch")
            st.dataframe(prc_df.style.format("{:.2%}"), use_container_width=True)

        st.divider()
        st.markdown("Custom Portfolio")
        raw_weights: list[float] = []
        default_slider = int(round(100 / n_assets))
        for ticker in tickers:
            raw_weights.append(
                float(
                    st.slider(
                        f"{ticker} slider",
                        min_value=0,
                        max_value=100,
                        value=default_slider,
                        step=1,
                        key=f"custom_weight_{ticker}",
                    )
                )
            )

        raw_sum = float(np.sum(raw_weights))
        if raw_sum == 0.0:
            custom_weights = np.full(n_assets, 1.0 / n_assets)
            st.warning("All custom slider values are zero; normalized weights reset to equal weight.")
        else:
            custom_weights = np.array(raw_weights) / raw_sum

        normalized_custom = pd.DataFrame({"Normalized Weight": custom_weights}, index=tickers)
        st.markdown("Normalized Custom Weights")
        st.dataframe(normalized_custom.style.format("{:.2%}"), use_container_width=True)

        custom_returns = compute_portfolio_returns(asset_returns, tuple(custom_weights.tolist()))
        custom_metrics = compute_performance_metrics(custom_returns, risk_free_rate_decimal)
        d1, d2, d3, d4, d5 = st.columns(5)
        d1.metric("Custom Ann. Return", f"{custom_metrics['Annualized Return']:.2%}")
        d2.metric("Custom Ann. Vol", f"{custom_metrics['Annualized Volatility']:.2%}")
        d3.metric("Custom Sharpe", f"{custom_metrics['Sharpe Ratio']:.3f}")
        d4.metric("Custom Sortino", f"{custom_metrics['Sortino Ratio']:.3f}")
        d5.metric("Custom Max Drawdown", f"{custom_metrics['Maximum Drawdown']:.2%}")

        st.divider()
        st.markdown("Efficient Frontier")
        st.caption(
            "The efficient frontier shows the highest expected return for each risk level under long-only "
            "constraints. The Capital Allocation Line (CAL) starts at the risk-free rate and touches the "
            "frontier at the tangency portfolio."
        )
        with st.spinner("Computing efficient frontier..."):
            frontier = compute_efficient_frontier(asset_returns, points=45)
        frontier_fig = go.Figure()
        if not frontier.empty:
            frontier_fig.add_trace(
                go.Scatter(
                    x=frontier["Annualized Volatility"],
                    y=frontier["Annualized Return"],
                    mode="lines",
                    name="Efficient Frontier",
                    line=dict(width=3),
                )
            )

        stock_metrics = {
            ticker: compute_performance_metrics(asset_returns[ticker], risk_free_rate_decimal)
            for ticker in tickers
        }
        frontier_fig.add_trace(
            go.Scatter(
                x=[stock_metrics[t]["Annualized Volatility"] for t in tickers],
                y=[stock_metrics[t]["Annualized Return"] for t in tickers],
                mode="markers+text",
                text=tickers,
                textposition="top center",
                name="Individual Stocks",
            )
        )

        point_data = {
            "Equal Weight": eq_metrics,
            "GMV": gmv_metrics,
            "Tangency": tangency_metrics,
            "Custom": custom_metrics,
        }
        for label, metrics in point_data.items():
            frontier_fig.add_trace(
                go.Scatter(
                    x=[metrics["Annualized Volatility"]],
                    y=[metrics["Annualized Return"]],
                    mode="markers",
                    name=label,
                    marker=dict(size=11),
                )
            )

        benchmark_metrics: dict[str, float] | None = None
        bench_series: pd.Series | None = None
        if benchmark_prices is not None:
            benchmark_ret = compute_daily_returns(benchmark_prices.to_frame(name=BENCHMARK_TICKER))
            bench_series = benchmark_ret[BENCHMARK_TICKER]
            benchmark_metrics = compute_performance_metrics(bench_series, risk_free_rate_decimal)
            frontier_fig.add_trace(
                go.Scatter(
                    x=[benchmark_metrics["Annualized Volatility"]],
                    y=[benchmark_metrics["Annualized Return"]],
                    mode="markers",
                    name="S&P 500 (^GSPC)",
                    marker=dict(size=11),
                )
            )

        tan_vol = tangency_metrics["Annualized Volatility"]
        tan_ret = tangency_metrics["Annualized Return"]
        if pd.notna(tan_vol) and tan_vol > 0:
            max_x = max(float(frontier["Annualized Volatility"].max()) if not frontier.empty else 0.0, tan_vol)
            cal_x = np.linspace(0.0, max_x * 1.15, 60)
            cal_slope = (tan_ret - risk_free_rate_decimal) / tan_vol
            cal_y = risk_free_rate_decimal + cal_slope * cal_x
            frontier_fig.add_trace(
                go.Scatter(
                    x=cal_x,
                    y=cal_y,
                    mode="lines",
                    name="Capital Allocation Line",
                    line=dict(dash="dash"),
                )
            )

        frontier_fig.update_layout(
            template="plotly_white",
            height=520,
            title="Efficient Frontier with Portfolio and Benchmark Points",
            xaxis_title="Annualized Volatility",
            yaxis_title="Annualized Return",
        )
        st.plotly_chart(frontier_fig, width="stretch")

        st.divider()
        st.markdown("Portfolio Comparison")
        wealth_df = pd.DataFrame(
            {
                "Equal Weight": (1.0 + eq_returns).cumprod() * 10_000,
                "GMV": (1.0 + gmv_returns).cumprod() * 10_000,
                "Tangency": (1.0 + tangency_returns).cumprod() * 10_000,
                "Custom": (1.0 + custom_returns).cumprod() * 10_000,
            }
        )
        if bench_series is not None:
            wealth_df["S&P 500 (^GSPC)"] = (1.0 + bench_series).cumprod() * 10_000

        wealth_compare_start = select_chart_start_date(
            wealth_df.index,
            "Portfolio comparison chart start date",
            "portfolio_compare_chart_start_date",
            start_date,
        )
        wealth_df = wealth_df.loc[wealth_df.index >= wealth_compare_start]

        if wealth_df.empty:
            st.warning("No portfolio comparison data is available for the selected start date.")
        else:
            wealth_fig = go.Figure()
            # Draw Equal Weight last with a high-contrast style so it remains visible
            # even when Custom starts at the same normalized weights.
            preferred_order = [
                "Custom",
                "GMV",
                "Tangency",
                "S&P 500 (^GSPC)",
                "Equal Weight",
            ]
            line_styles = {
                "Equal Weight": {"width": 4, "dash": "solid", "color": "black"},
                "Custom": {"width": 2, "dash": "dot"},
                "GMV": {"width": 2, "dash": "solid"},
                "Tangency": {"width": 2, "dash": "solid"},
                "S&P 500 (^GSPC)": {"width": 2, "dash": "dash"},
            }

            ordered_labels = [label for label in preferred_order if label in wealth_df.columns]
            for label in ordered_labels:
                wealth_fig.add_trace(
                    go.Scatter(
                        x=wealth_df.index,
                        y=wealth_df[label],
                        mode="lines",
                        name=label,
                        line=line_styles.get(label, {"width": 2}),
                    )
                )
            wealth_fig.update_layout(
                template="plotly_white",
                height=430,
                title="Cumulative Wealth Comparison Across Portfolios",
                xaxis_title="Date",
                yaxis_title="Cumulative Wealth (USD)",
            )
            st.plotly_chart(wealth_fig, width="stretch")

        comparison = {
            "Equal Weight": eq_metrics,
            "GMV": gmv_metrics,
            "Tangency": tangency_metrics,
            "Custom": custom_metrics,
        }
        if benchmark_metrics is not None:
            comparison["S&P 500 (^GSPC)"] = benchmark_metrics

        comp_df = pd.DataFrame(comparison).T
        comp_fmt = comp_df.copy()
        for col in ["Annualized Return", "Annualized Volatility", "Maximum Drawdown"]:
            comp_fmt[col] = comp_fmt[col].map(lambda x: f"{x:.2%}")
        for col in ["Sharpe Ratio", "Sortino Ratio"]:
            comp_fmt[col] = comp_fmt[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
        st.dataframe(comp_fmt, use_container_width=True)