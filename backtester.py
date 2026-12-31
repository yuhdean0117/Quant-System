"""台股無未來函數事件回測引擎與參數最佳化模組（backtester）。

核心嚴謹性設計：
1. 杜絕未來函數（No Look-ahead Bias）：
   - T 日收盤後依 T 日指標產生買進／賣出訊號（signal[t]）。
   - 實際撮合於 T+1 日開盤價（Open[t+1]）執行，並加上單邊滑價（slippage_bps）。
2. 台股真實成本與稅制：
   - 買進與賣出皆計入券商手續費：max(最低手續費, floor(成交金額 × 0.1425% × 折讓))。
   - 賣出依標的白名單規則自動區分證交稅：一般股票 0.3%、ETF（00 開頭）0.1%。
   - 預設以整張（1,000 股）或零股（1 股）下單，嚴格受可用現金約束。
3. 真實風控出場模型：
   - 支援固定停損（Stop Loss %）、固定停利（Take Profit %）與移動停利（Trailing Stop %）。
   - 若當日跳空開盤直接跌破停損價，依較不利之開盤價成交，絕不以理想價美化回測。
4. 完整績效輸出：
   - 總報酬率、年化報酬率（CAGR）、最大回撤（MDD）、夏普比率（Sharpe）、勝率、
     平均賺賠比、獲利因子（Profit Factor）、同期買進持有（Buy & Hold）對照、淨值曲線與逐筆交易明細。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any

import numpy as np
import pandas as pd

from config import CostConfig
from strategy_engine import (
    IndicatorParams,
    STRATEGY_CATALOG,
    compute_indicators,
    generate_strategy_signals,
)


@dataclass(frozen=True)
class BacktestConfig:
    """回測資金、部位與風控參數。"""

    initial_capital: float = 1_000_000.0
    position_ratio: float = 0.95        # 單筆投入可用現金比例
    lot_size: int = 1000                # 下單單位（1000=整張, 1=零股）
    auto_odd_lot_fallback: bool = True  # 高價股 1 整張超過預算時自動改以零股下單（避免 0 交易）
    stop_loss_pct: float = 0.08         # 固定停損（0 表示停用）
    take_profit_pct: float = 0.25       # 固定停利（0 表示停用）
    trailing_stop_pct: float = 0.10     # 高點回落移動停利（0 表示停用）
    cooldown_days: int = 3              # 觸發停損後的冷卻交易日（防止隔天立刻追買被巴）
    enforce_price_limits: bool = True   # 台股 10% 漲跌停寫實撮合（鎖漲停買不到／鎖跌停延後賣）
    use_market_filter: bool = False     # 大盤多空濾網（加權指數站上均線才允許開新倉）
    market_ma_window: int = 60          # 大盤濾網均線天數（預設季線 60 日）
    cost: CostConfig = CostConfig()


@dataclass
class BacktestResult:
    """回測完整結果結構。"""

    symbol: str
    strategy_id: str
    metrics: dict[str, Any]
    equity_df: pd.DataFrame
    trades_df: pd.DataFrame


def calc_buy_fee(amount: float, cost: CostConfig) -> float:
    """計算買進手續費（無條件捨去至整數，並套用最低手續費）。"""
    raw = math.floor(amount * cost.effective_commission_rate())
    return float(max(cost.min_commission, raw)) if amount > 0 else 0.0


def calc_sell_cost(amount: float, symbol: str, cost: CostConfig) -> tuple[float, float]:
    """計算賣出手續費與證交稅（依股票 0.3% / ETF 0.1% 自動區分）。"""
    fee = float(max(cost.min_commission, math.floor(amount * cost.effective_commission_rate()))) if amount > 0 else 0.0
    tax = float(math.floor(amount * cost.tax_rate_for(symbol))) if amount > 0 else 0.0
    return fee, tax


def run_backtest(
    ind_df: pd.DataFrame,
    signals: pd.Series,
    symbol: str,
    strategy_id: str = "ma_trend",
    cfg: BacktestConfig | None = None,
    market_df: pd.DataFrame | None = None,
) -> BacktestResult:
    """執行嚴格 T+1 開盤成交之歷史回測（支援大盤多空濾網與台股 10% 漲跌停寫實撮合）。"""
    bc = cfg or BacktestConfig()
    if ind_df.empty or len(ind_df) < 10:
        empty_eq = pd.DataFrame(columns=["Date", "Close", "Equity", "Benchmark", "Drawdown"])
        empty_tr = pd.DataFrame(columns=["進場日", "出場日", "買進價", "賣出價", "股數", "手續費與稅", "淨損益", "報酬率%", "出場原因"])
        return BacktestResult(symbol, strategy_id, {"error": "歷史資料筆數不足"}, empty_eq, empty_tr)

    df = ind_df.copy()
    sig = signals.reindex(df.index).fillna(0).astype(int)

    dates = df.index
    opens = df["Open"].to_numpy(dtype=float)
    highs = df["High"].to_numpy(dtype=float)
    lows = df["Low"].to_numpy(dtype=float)
    closes = df["Close"].to_numpy(dtype=float)
    sig_vals = sig.to_numpy(dtype=int)

    # 大盤多空濾網（嚴格只用 T 日以前已知的大盤均線，絕無未來函數）
    market_ok = np.ones(len(df), dtype=bool)
    market_filter_active = False
    if bc.use_market_filter and market_df is not None and not market_df.empty and "Close" in market_df.columns:
        m_close = market_df["Close"].sort_index()
        m_ma = m_close.rolling(bc.market_ma_window, min_periods=min(20, bc.market_ma_window)).mean()
        m_bull = (m_close >= m_ma).reindex(dates, method="ffill").fillna(True)
        market_ok = m_bull.to_numpy(dtype=bool)
        market_filter_active = True

    slip = bc.cost.slippage_bps / 10_000.0
    cash = float(bc.initial_capital)
    shares = 0
    entry_price = 0.0
    entry_date = None
    entry_fee_paid = 0.0
    peak_price_since_entry = 0.0

    # T 日收盤訊號排程到 T+1 日開盤執行（零未來函數！）
    pending_action = 0  # 1=隔日開盤買進, -1=隔日開盤賣出
    cooldown_left = 0
    used_odd_lot_fallback = False
    blocked_limit_up = 0
    delayed_limit_down = 0

    equities = np.empty(len(df), dtype=float)
    position_flags = np.zeros(len(df), dtype=int)
    trades: list[dict[str, Any]] = []
    total_fees_taxes = 0.0

    for i in range(len(df)):
        o, h, l, c = opens[i], highs[i], lows[i], closes[i]
        dt = dates[i]
        prev_c = closes[i - 1] if i > 0 else o
        # 台股 10% 漲跌停判定（以 ±9.5% 作為除權息還原後的穩健門檻）
        open_chg = (o - prev_c) / prev_c if prev_c > 0 else 0.0
        is_limit_up_open = bc.enforce_price_limits and i > 0 and open_chg >= 0.095
        is_limit_down_locked = bc.enforce_price_limits and i > 0 and open_chg <= -0.095 and abs(o - l) <= max(0.01, prev_c * 0.002)

        carry_sell_next_day = False

        # 1) 執行前一日收盤產生的 T+1 開盤委託
        if pending_action == 1 and shares == 0:
            if is_limit_up_open:
                blocked_limit_up += 1
            else:
                exec_buy = o * (1.0 + slip)
                budget = cash * bc.position_ratio
                eff_rate = bc.cost.effective_commission_rate()
                max_shares = int(budget / (exec_buy * (1.0 + eff_rate)))
                qty = (max_shares // bc.lot_size) * bc.lot_size
                if qty == 0 and bc.lot_size > 1 and bc.auto_odd_lot_fallback and max_shares > 0:
                    qty = max_shares
                    used_odd_lot_fallback = True
                if qty > 0:
                    amt = qty * exec_buy
                    buy_fee = calc_buy_fee(amt, bc.cost)
                    if amt + buy_fee <= cash:
                        cash -= amt + buy_fee
                        shares = qty
                        entry_price = exec_buy
                        entry_date = dt
                        entry_fee_paid = buy_fee
                        peak_price_since_entry = max(exec_buy, h)
                        total_fees_taxes += buy_fee
        elif pending_action == -1 and shares > 0:
            if is_limit_down_locked:
                # 一字鎖跌停賣不掉，遞延至下一交易日開盤賣出
                delayed_limit_down += 1
                carry_sell_next_day = True
            else:
                exec_sell = o * (1.0 - slip)
                amt = shares * exec_sell
                sell_fee, sell_tax = calc_sell_cost(amt, symbol, bc.cost)
                cash += amt - sell_fee - sell_tax
                total_cost = entry_fee_paid + sell_fee + sell_tax
                net_pnl = (exec_sell - entry_price) * shares - total_cost
                ret_pct = (net_pnl / (entry_price * shares + entry_fee_paid)) * 100.0
                total_fees_taxes += sell_fee + sell_tax
                trades.append(
                    {
                        "進場日": entry_date.strftime("%Y-%m-%d") if entry_date is not None else "",
                        "出場日": dt.strftime("%Y-%m-%d"),
                        "買進價": round(entry_price, 2),
                        "賣出價": round(exec_sell, 2),
                        "股數": int(shares),
                        "手續費與稅": round(total_cost, 0),
                        "淨損益": round(net_pnl, 0),
                        "報酬率%": round(ret_pct, 2),
                        "出場原因": "策略賣出訊號",
                    }
                )
                shares = 0
                entry_price = 0.0
                entry_date = None
                peak_price_since_entry = 0.0

        pending_action = -1 if carry_sell_next_day else 0

        # 2) 若目前持有部位，檢查當日盤中停損／移動停利／固定停利
        if shares > 0 and not carry_sell_next_day:
            peak_price_since_entry = max(peak_price_since_entry, o)
            exit_reason = None
            exit_trigger_price = None

            if bc.stop_loss_pct > 0:
                sl_price = entry_price * (1.0 - bc.stop_loss_pct)
                if o <= sl_price:
                    exit_reason = "跳空停損"
                    exit_trigger_price = o
                elif l <= sl_price:
                    exit_reason = "觸價停損"
                    exit_trigger_price = sl_price

            if exit_reason is None and bc.trailing_stop_pct > 0:
                trail_price = peak_price_since_entry * (1.0 - bc.trailing_stop_pct)
                if o <= trail_price and peak_price_since_entry > entry_price * 1.01:
                    exit_reason = "跳空移動停利"
                    exit_trigger_price = o
                elif l <= trail_price and peak_price_since_entry > entry_price * 1.01:
                    exit_reason = "移動停利"
                    exit_trigger_price = trail_price

            if exit_reason is None and bc.take_profit_pct > 0:
                tp_price = entry_price * (1.0 + bc.take_profit_pct)
                if o >= tp_price:
                    exit_reason = "跳空停利"
                    exit_trigger_price = o
                elif h >= tp_price:
                    exit_reason = "達標停利"
                    exit_trigger_price = tp_price

            if exit_reason is not None and exit_trigger_price is not None:
                if is_limit_down_locked:
                    delayed_limit_down += 1
                    pending_action = -1
                else:
                    exec_sell = exit_trigger_price * (1.0 - slip)
                    amt = shares * exec_sell
                    sell_fee, sell_tax = calc_sell_cost(amt, symbol, bc.cost)
                    cash += amt - sell_fee - sell_tax
                    total_cost = entry_fee_paid + sell_fee + sell_tax
                    net_pnl = (exec_sell - entry_price) * shares - total_cost
                    ret_pct = (net_pnl / (entry_price * shares + entry_fee_paid)) * 100.0
                    total_fees_taxes += sell_fee + sell_tax
                    trades.append(
                        {
                            "進場日": entry_date.strftime("%Y-%m-%d") if entry_date is not None else "",
                            "出場日": dt.strftime("%Y-%m-%d"),
                            "買進價": round(entry_price, 2),
                            "賣出價": round(exec_sell, 2),
                            "股數": int(shares),
                            "手續費與稅": round(total_cost, 0),
                            "淨損益": round(net_pnl, 0),
                            "報酬率%": round(ret_pct, 2),
                            "出場原因": exit_reason,
                        }
                    )
                    shares = 0
                    entry_price = 0.0
                    entry_date = None
                    peak_price_since_entry = 0.0
                    if "停損" in exit_reason and bc.cooldown_days > 0:
                        cooldown_left = bc.cooldown_days
            else:
                peak_price_since_entry = max(peak_price_since_entry, h)

        # 3) 收盤計算當日總權益
        equities[i] = cash + shares * c
        position_flags[i] = 1 if shares > 0 else 0

        # 4) 依當日收盤訊號排程明日開盤動作（最後一日不排程）
        if i < len(df) - 1 and pending_action == 0:
            if shares == 0 and sig_vals[i] == 1:
                if cooldown_left > 0:
                    cooldown_left -= 1
                elif market_ok[i]:
                    pending_action = 1
            elif shares > 0 and sig_vals[i] == -1:
                pending_action = -1
            elif shares == 0 and cooldown_left > 0:
                cooldown_left -= 1

    # 計算績效統計指標
    eq_series = pd.Series(equities, index=dates)
    running_max = eq_series.cummax()
    dd_series = (eq_series / running_max - 1.0) * 100.0

    # 買進持有基準（以首日收盤價等額投入）
    bench_series = bc.initial_capital * (df["Close"] / float(closes[0]))

    final_equity = float(equities[-1])
    total_return_pct = (final_equity / bc.initial_capital - 1.0) * 100.0
    bh_return_pct = (float(closes[-1]) / float(closes[0]) - 1.0) * 100.0

    days_span = max(1, (dates[-1] - dates[0]).days)
    years_span = days_span / 365.25
    cagr_pct = ((final_equity / bc.initial_capital) ** (1.0 / years_span) - 1.0) * 100.0 if final_equity > 0 and years_span > 0.05 else total_return_pct
    mdd_pct = float(dd_series.min())  # 負值（例如 -14.2%）

    daily_ret = eq_series.pct_change().dropna()
    sharpe = 0.0
    if len(daily_ret) > 5 and float(daily_ret.std()) > 1e-12:
        # 假設台灣無風險年利率約 1.5%
        rf_daily = 0.015 / 252.0
        sharpe = float((daily_ret.mean() - rf_daily) / daily_ret.std() * np.sqrt(252.0))

    trades_df = pd.DataFrame(trades)
    if not trades_df.empty:
        wins = trades_df[trades_df["淨損益"] > 0]
        losses = trades_df[trades_df["淨損益"] <= 0]
        win_rate = len(wins) / len(trades_df) * 100.0
        avg_win = float(wins["報酬率%"].mean()) if not wins.empty else 0.0
        avg_loss = float(losses["報酬率%"].mean()) if not losses.empty else 0.0
        gross_profit = float(wins["淨損益"].sum()) if not wins.empty else 0.0
        gross_loss = abs(float(losses["淨損益"].sum())) if not losses.empty else 0.0
        profit_factor = (gross_profit / gross_loss) if gross_loss > 0 else (99.0 if gross_profit > 0 else 0.0)
    else:
        win_rate = avg_win = avg_loss = profit_factor = 0.0

    exposure_pct = float(position_flags.mean() * 100.0)
    tax_rate_pct = bc.cost.tax_rate_for(symbol) * 100.0
    unrealized_pnl = 0.0
    unrealized_pct = 0.0
    if shares > 0 and entry_price > 0:
        unrealized_pnl = (float(closes[-1]) - entry_price) * shares - entry_fee_paid
        unrealized_pct = (unrealized_pnl / (entry_price * shares + entry_fee_paid)) * 100.0

    metrics = {
        "symbol": symbol,
        "strategy_id": strategy_id,
        "start_date": dates[0].strftime("%Y-%m-%d"),
        "end_date": dates[-1].strftime("%Y-%m-%d"),
        "initial_capital": round(bc.initial_capital, 0),
        "final_equity": round(final_equity, 0),
        "total_return_pct": round(total_return_pct, 2),
        "cagr_pct": round(cagr_pct, 2),
        "bh_return_pct": round(bh_return_pct, 2),
        "mdd_pct": round(mdd_pct, 2),
        "sharpe": round(sharpe, 2),
        "trade_count": len(trades_df),
        "win_rate_pct": round(win_rate, 1),
        "avg_win_pct": round(avg_win, 2),
        "avg_loss_pct": round(avg_loss, 2),
        "profit_factor": round(profit_factor, 2),
        "exposure_pct": round(exposure_pct, 1),
        "total_fees_taxes": round(total_fees_taxes, 0),
        "tax_rate_pct": round(tax_rate_pct, 2),
        "holding_at_end": bool(shares > 0),
        "unrealized_pnl": round(unrealized_pnl, 0),
        "unrealized_pct": round(unrealized_pct, 2),
        "used_odd_lot_fallback": used_odd_lot_fallback,
        "blocked_limit_up": blocked_limit_up,
        "delayed_limit_down": delayed_limit_down,
        "market_filter_active": market_filter_active,
    }

    equity_df = pd.DataFrame(
        {
            "Date": dates.strftime("%Y-%m-%d"),
            "Close": np.round(closes, 2),
            "Equity": np.round(equities, 0),
            "Benchmark": np.round(bench_series.to_numpy(dtype=float), 0),
            "Drawdown": np.round(dd_series.to_numpy(dtype=float), 2),
            "Position": position_flags,
        }
    )
    return BacktestResult(symbol, strategy_id, metrics, equity_df, trades_df)


def compare_all_strategies(
    ind_df: pd.DataFrame,
    symbol: str,
    cfg: BacktestConfig | None = None,
    market_df: pd.DataFrame | None = None,
    kd_buy_th: float = 35.0,
    vol_ratio_th: float = 1.2,
) -> pd.DataFrame:
    """單檔標的「5 大策略＋買進持有」一鍵橫向 PK 比較表。"""
    bc = cfg or BacktestConfig()
    rows: list[dict[str, Any]] = []
    bh_ref: dict[str, Any] | None = None

    for strat_id, strat_name in STRATEGY_CATALOG.items():
        sig = generate_strategy_signals(
            ind_df,
            strategy_id=strat_id,
            kd_buy_th=kd_buy_th,
            vol_ratio_th=vol_ratio_th,
        )
        res = run_backtest(ind_df, sig, symbol=symbol, strategy_id=strat_id, cfg=bc, market_df=market_df)
        m = res.metrics
        if "error" in m:
            continue
        if bh_ref is None:
            # 計算同期買進持有基準 MDD 與年化報酬
            closes = ind_df["Close"].to_numpy(dtype=float)
            bh_eq = pd.Series(bc.initial_capital * (closes / closes[0]))
            bh_mdd = float(((bh_eq / bh_eq.cummax()) - 1.0).min() * 100.0)
            days_span = max(1, (ind_df.index[-1] - ind_df.index[0]).days)
            yrs = days_span / 365.25
            bh_cagr = (((closes[-1] / closes[0]) ** (1.0 / yrs)) - 1.0) * 100.0 if yrs > 0.05 else m["bh_return_pct"]
            bh_ret = bh_eq.pct_change().dropna()
            bh_sharpe = float((bh_ret.mean() - 0.015 / 252.0) / bh_ret.std() * np.sqrt(252.0)) if float(bh_ret.std()) > 1e-12 else 0.0
            bh_ref = {
                "策略代號": "buy_hold",
                "策略名稱": "📌 同期買進持有（買著不動基準）",
                "總報酬%": m["bh_return_pct"],
                "年化CAGR%": round(bh_cagr, 2),
                "最大回撤MDD%": round(bh_mdd, 2),
                "夏普Sharpe": round(bh_sharpe, 2),
                "勝率%": 100.0 if m["bh_return_pct"] > 0 else 0.0,
                "交易次數": 1,
                "獲利因子": 0.0,
                "持有時間%": 100.0,
            }

        rows.append(
            {
                "策略代號": strat_id,
                "策略名稱": strat_name,
                "總報酬%": m["total_return_pct"],
                "年化CAGR%": m["cagr_pct"],
                "最大回撤MDD%": m["mdd_pct"],
                "夏普Sharpe": m["sharpe"],
                "勝率%": m["win_rate_pct"],
                "交易次數": m["trade_count"],
                "獲利因子": m["profit_factor"],
                "持有時間%": m["exposure_pct"],
            }
        )

    if not rows:
        return pd.DataFrame()
    out_df = pd.DataFrame(rows).sort_values(by=["夏普Sharpe", "總報酬%"], ascending=[False, False])
    if bh_ref is not None:
        out_df = pd.concat([out_df, pd.DataFrame([bh_ref])], ignore_index=True)
    return out_df.reset_index(drop=True)


def grid_search_optimize(
    ohlcv: pd.DataFrame,
    symbol: str,
    strategy_id: str,
    base_cfg: BacktestConfig,
    stop_losses: list[float] | None = None,
    take_profits: list[float] | None = None,
    ma_shorts: list[int] | None = None,
    ma_mids: list[int] | None = None,
    market_df: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """策略參數網格掃描最佳化（依夏普比率與年化報酬排序，並註明交易次數以防過擬合）。"""
    sl_list = stop_losses or [0.05, 0.08, 0.12]
    tp_list = take_profits or [0.15, 0.25, 0.0]
    ms_list = ma_shorts or [5, 10]
    mm_list = ma_mids or [20, 30]

    rows: list[dict[str, Any]] = []
    for ms in ms_list:
        for mm in mm_list:
            if ms >= mm:
                continue
            ind = compute_indicators(ohlcv, IndicatorParams(ma_short=ms, ma_mid=mm))
            sig = generate_strategy_signals(ind, strategy_id=strategy_id)
            for sl in sl_list:
                for tp in tp_list:
                    cfg = BacktestConfig(
                        initial_capital=base_cfg.initial_capital,
                        position_ratio=base_cfg.position_ratio,
                        lot_size=base_cfg.lot_size,
                        auto_odd_lot_fallback=base_cfg.auto_odd_lot_fallback,
                        stop_loss_pct=sl,
                        take_profit_pct=tp,
                        trailing_stop_pct=base_cfg.trailing_stop_pct,
                        cooldown_days=base_cfg.cooldown_days,
                        enforce_price_limits=base_cfg.enforce_price_limits,
                        use_market_filter=base_cfg.use_market_filter,
                        market_ma_window=base_cfg.market_ma_window,
                        cost=base_cfg.cost,
                    )
                    res = run_backtest(ind, sig, symbol, strategy_id, cfg, market_df=market_df)
                    m = res.metrics
                    if "error" in m:
                        continue
                    rows.append(
                        {
                            "短均線": ms,
                            "中均線": mm,
                            "停損%": f"{sl*100:.0f}%" if sl > 0 else "停用",
                            "停利%": f"{tp*100:.0f}%" if tp > 0 else "停用",
                            "總報酬%": m["total_return_pct"],
                            "年化CAGR%": m["cagr_pct"],
                            "最大回撤MDD%": m["mdd_pct"],
                            "夏普Sharpe": m["sharpe"],
                            "勝率%": m["win_rate_pct"],
                            "交易次數": m["trade_count"],
                            "獲利因子": m["profit_factor"],
                        }
                    )

    if not rows:
        return pd.DataFrame()
    return pd.DataFrame(rows).sort_values(
        by=["夏普Sharpe", "年化CAGR%"], ascending=[False, False]
    ).reset_index(drop=True)


def walk_forward_optimize(
    ohlcv: pd.DataFrame,
    symbol: str,
    strategy_id: str,
    base_cfg: BacktestConfig,
    train_ratio: float = 0.70,
    top_k: int = 10,
    stop_losses: list[float] | None = None,
    take_profits: list[float] | None = None,
    ma_shorts: list[int] | None = None,
    ma_mids: list[int] | None = None,
    market_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, str]]:
    """樣本內／樣本外切分驗證（前 70% 找最佳參數 → 後 30% 未見資料盲測驗收防過擬合）。"""
    if len(ohlcv) < 120:
        return pd.DataFrame(), {"error": "歷史資料少於 120 個交易日，建議改選 2 年以上區間進行 70/30 盲測。"}

    split_idx = int(len(ohlcv) * train_ratio)
    train_df = ohlcv.iloc[:split_idx]
    # 盲測期計算均線需要前 65 天暖機，回測績效只從 split_idx 開始嚴格切齊！
    warmup = min(65, split_idx)
    test_with_warmup = ohlcv.iloc[split_idx - warmup :]
    test_start_dt = ohlcv.index[split_idx]

    sl_list = stop_losses or [0.05, 0.08, 0.12]
    tp_list = take_profits or [0.15, 0.25, 0.0]
    ms_list = ma_shorts or [5, 10]
    mm_list = ma_mids or [20, 30]

    train_candidates: list[dict[str, Any]] = []
    for ms in ms_list:
        for mm in mm_list:
            if ms >= mm:
                continue
            ind_tr = compute_indicators(train_df, IndicatorParams(ma_short=ms, ma_mid=mm))
            sig_tr = generate_strategy_signals(ind_tr, strategy_id=strategy_id)
            for sl in sl_list:
                for tp in tp_list:
                    cfg = BacktestConfig(
                        initial_capital=base_cfg.initial_capital,
                        position_ratio=base_cfg.position_ratio,
                        lot_size=base_cfg.lot_size,
                        auto_odd_lot_fallback=base_cfg.auto_odd_lot_fallback,
                        stop_loss_pct=sl,
                        take_profit_pct=tp,
                        trailing_stop_pct=base_cfg.trailing_stop_pct,
                        cooldown_days=base_cfg.cooldown_days,
                        enforce_price_limits=base_cfg.enforce_price_limits,
                        use_market_filter=base_cfg.use_market_filter,
                        market_ma_window=base_cfg.market_ma_window,
                        cost=base_cfg.cost,
                    )
                    res_tr = run_backtest(ind_tr, sig_tr, symbol, strategy_id, cfg, market_df=market_df)
                    m_tr = res_tr.metrics
                    if "error" in m_tr:
                        continue
                    train_candidates.append(
                        {"ms": ms, "mm": mm, "sl": sl, "tp": tp, "cfg": cfg, "m_tr": m_tr}
                    )

    if not train_candidates:
        return pd.DataFrame(), {"error": "訓練期無有效參數結果。"}

    train_candidates.sort(key=lambda x: (x["m_tr"]["sharpe"], x["m_tr"]["cagr_pct"]), reverse=True)
    selected = train_candidates[:top_k]

    rows: list[dict[str, Any]] = []
    for item in selected:
        ms, mm, sl, tp = item["ms"], item["mm"], item["sl"], item["tp"]
        m_tr = item["m_tr"]
        ind_te_full = compute_indicators(test_with_warmup, IndicatorParams(ma_short=ms, ma_mid=mm))
        sig_te_full = generate_strategy_signals(ind_te_full, strategy_id=strategy_id)
        ind_te = ind_te_full.loc[ind_te_full.index >= test_start_dt]
        sig_te = sig_te_full.loc[sig_te_full.index >= test_start_dt]
        res_te = run_backtest(ind_te, sig_te, symbol, strategy_id, item["cfg"], market_df=market_df)
        m_te = res_te.metrics
        if "error" in m_te:
            continue

        tr_cagr = float(m_tr["cagr_pct"])
        te_ret = float(m_te["total_return_pct"])
        te_sh = float(m_te["sharpe"])
        te_trades = int(m_te["trade_count"])

        if te_trades == 0:
            verdict = "⚪ 盲測期未觸發交易"
        elif te_ret > 0 and te_sh >= 0.5:
            verdict = "✅ 樣本外通過（表現穩健）"
        elif te_ret > 0:
            verdict = "🟡 樣本外小賺（中度穩健）"
        elif tr_cagr > 10 and te_ret < -3:
            verdict = "⚠️ 疑似過擬合（訓練強、盲測虧）"
        else:
            verdict = "🔴 盲測期偏弱（不建議採用）"

        rows.append(
            {
                "短均線": ms,
                "中均線": mm,
                "停損%": f"{sl*100:.0f}%" if sl > 0 else "停用",
                "停利%": f"{tp*100:.0f}%" if tp > 0 else "停用",
                "訓練期年化%": m_tr["cagr_pct"],
                "訓練期Sharpe": m_tr["sharpe"],
                "盲測期總報酬%": m_te["total_return_pct"],
                "盲測期MDD%": m_te["mdd_pct"],
                "盲測期Sharpe": m_te["sharpe"],
                "盲測交易數": te_trades,
                "穩健度評語": verdict,
            }
        )

    split_meta = {
        "train_range": f"{train_df.index[0].strftime('%Y-%m-%d')} ～ {train_df.index[-1].strftime('%Y-%m-%d')}",
        "test_range": f"{test_start_dt.strftime('%Y-%m-%d')} ～ {ohlcv.index[-1].strftime('%Y-%m-%d')}",
    }
    return pd.DataFrame(rows), split_meta
