"""台股量化投資系統 — 離線自動化單元測試（test_quant.py）。

驗證項目：
1. OHLCV 缺值填補、異常非正值與 MultiIndex 欄位標準化
2. 台版遞迴平滑 KD（9, 3, 3）數學精準度
3. 零未來函數（No Look-ahead Bias）嚴格證明
4. 台股交易成本（0.1425% 折讓、最低手續費、一般股 0.3% vs ETF 0.1% 證交稅）
5. T+1 開盤成交與跳空停損保守撮合驗證
6. 多因子選股掃描、Excel 位元組產生與參數網格最佳化
"""

from __future__ import annotations

from io import BytesIO
import os
from pathlib import Path
import sys
import tempfile
import time

import numpy as np
import openpyxl
import pandas as pd

from backtester import (
    BacktestConfig,
    calc_buy_fee,
    calc_sell_cost,
    compare_all_strategies,
    grid_search_optimize,
    run_backtest,
    walk_forward_optimize,
)
import cli_runner
from config import CostConfig, is_etf_symbol
from data_loader import (
    clean_ohlcv_dataframe,
    clear_today_cache,
    generate_synthetic_ohlcv,
    prune_old_cache,
)
from scanner import dataframe_to_excel_bytes, scan_watchlist
from strategy_engine import IndicatorParams, compute_indicators, compute_taiwan_kd, generate_strategy_signals


def test_ohlcv_cleaning() -> None:
    dates = pd.bdate_range("2025-01-02", periods=6)
    cols = pd.MultiIndex.from_tuples(
        [("Open", "2330.TW"), ("High", "2330.TW"), ("Low", "2330.TW"), ("Close", "2330.TW"), ("Volume", "2330.TW")]
    )
    raw = pd.DataFrame(
        [
            [100.0, 102.0, 99.0, 101.0, 1000],
            [np.nan, np.nan, np.nan, np.nan, np.nan],  # 停牌缺值
            [-5.0, 105.0, 100.0, 104.0, 2000],          # 開盤異常負值
            [104.0, 103.0, 106.0, 105.0, 1500],         # 高低倒掛
            [105.0, 107.0, 104.0, 106.0, 1800],
            [106.0, 108.0, 105.0, 107.0, 2100],
        ],
        index=dates,
        columns=cols,
    )
    cleaned = clean_ohlcv_dataframe(raw)
    assert list(cleaned.columns) == ["Open", "High", "Low", "Close", "Volume"]
    assert len(cleaned) == 6
    assert cleaned["Close"].iloc[1] == 101.0
    assert cleaned["Volume"].iloc[1] == 0.0
    assert (cleaned["High"] >= cleaned["Low"]).all()
    assert (cleaned["Open"] > 0).all()
    print("[PASS] test_ohlcv_cleaning")


def test_taiwan_kd_exactness() -> None:
    idx = pd.bdate_range("2025-01-02", periods=3)
    h = pd.Series([100.0, 110.0, 120.0], index=idx)
    l = pd.Series([90.0, 95.0, 100.0], index=idx)
    c = pd.Series([100.0, 105.0, 120.0], index=idx)
    rsv, k, d = compute_taiwan_kd(h, l, c, n=9, smooth_k=3, smooth_d=3)
    # Day 0: RSV=(100-90)/(100-90)*100=100; K0=2/3*50+1/3*100=66.6667; D0=2/3*50+1/3*66.6667=55.5556
    assert abs(rsv.iloc[0] - 100.0) < 1e-9
    assert abs(k.iloc[0] - (2 / 3 * 50 + 1 / 3 * 100)) < 1e-9
    assert abs(d.iloc[0] - (2 / 3 * 50 + 1 / 3 * k.iloc[0])) < 1e-9
    # Day 1: low_n=90, high_n=110 -> RSV=(105-90)/20*100=75
    expected_k1 = 2 / 3 * k.iloc[0] + 1 / 3 * 75.0
    assert abs(k.iloc[1] - expected_k1) < 1e-9
    print("[PASS] test_taiwan_kd_exactness")


def test_zero_lookahead_bias() -> None:
    df = generate_synthetic_ohlcv(days=180, seed=7)
    ind_full = compute_indicators(df)
    sig_full = generate_strategy_signals(ind_full, strategy_id="multi_factor")

    # 劇烈篡改第 120 天之後的所有未來股價，確認第 119 天及以前的指標與訊號完全不變
    df_mut = df.copy()
    df_mut.iloc[120:, :4] *= 3.5
    ind_mut = compute_indicators(df_mut)
    sig_mut = generate_strategy_signals(ind_mut, strategy_id="multi_factor")

    pd.testing.assert_frame_equal(ind_full.iloc[:120], ind_mut.iloc[:120])
    pd.testing.assert_series_equal(sig_full.iloc[:120], sig_mut.iloc[:120])
    print("[PASS] test_zero_lookahead_bias")


def test_taiwan_costs_and_tax() -> None:
    cost = CostConfig(commission_discount=0.28, min_commission=20.0)
    assert not is_etf_symbol("2330")
    assert is_etf_symbol("0050")
    assert is_etf_symbol("00685L")

    # 成交 100,000 元：手續費 floor(100000 * 0.001425 * 0.28) = floor(39.9) = 39 元
    assert calc_buy_fee(100_000.0, cost) == 39.0
    # 成交 10,000 元：觸發最低手續費 20 元
    assert calc_buy_fee(10_000.0, cost) == 20.0

    # 一般股賣出 100,000 元：證交稅 0.3% = 300 元
    fee_s, tax_s = calc_sell_cost(100_000.0, "2330", cost)
    assert fee_s == 39.0 and tax_s == 300.0
    # ETF 賣出 100,000 元：證交稅 0.1% = 100 元
    fee_e, tax_e = calc_sell_cost(100_000.0, "0050", cost)
    assert fee_e == 39.0 and tax_e == 100.0
    print("[PASS] test_taiwan_costs_and_tax")


def test_backtest_t1_and_gap_stoploss() -> None:
    dates = pd.bdate_range("2025-02-03", periods=12)
    df = pd.DataFrame(
        {
            "Open":  [100, 100, 102, 103,  88,  90,  91,  92,  93,  94,  95,  96],
            "High":  [101, 101, 104, 105,  89,  91,  92,  93,  94,  95,  96,  97],
            "Low":   [ 99,  99, 101, 102,  87,  89,  90,  91,  92,  93,  94,  95],
            "Close": [100, 100, 103, 104,  88,  90,  91,  92,  93,  94,  95,  96],
            "Volume":[1e6] * 12,
        },
        index=dates,
    )
    # Day 1 收盤產生買進訊號 -> 必須在 Day 2 開盤(102)成交；Day 4 跳空開盤 88 (< 102*0.92=93.84) 必須以 88 跳空停損！
    sig = pd.Series(0, index=dates, dtype=int)
    sig.iloc[1] = 1
    cfg = BacktestConfig(
        initial_capital=1_000_000.0,
        stop_loss_pct=0.08,
        take_profit_pct=0.0,
        trailing_stop_pct=0.0,
        cost=CostConfig(commission_discount=0.28, slippage_bps=0.0),
    )
    res = run_backtest(df, sig, symbol="2330", strategy_id="ma_trend", cfg=cfg)
    assert len(res.trades_df) == 1
    tr = res.trades_df.iloc[0]
    assert tr["進場日"] == dates[2].strftime("%Y-%m-%d")
    assert tr["買進價"] == 102.0
    assert tr["出場日"] == dates[4].strftime("%Y-%m-%d")
    assert tr["賣出價"] == 88.0
    assert tr["出場原因"] == "跳空停損"
    print("[PASS] test_backtest_t1_and_gap_stoploss")


def test_scanner_excel_and_optimizer() -> None:
    mock_map = {
        "2330": generate_synthetic_ohlcv(days=260, start_price=950.0, drift=0.001, seed=11),
        "0050": generate_synthetic_ohlcv(days=260, start_price=185.0, drift=0.0008, seed=22),
        "00685L": generate_synthetic_ohlcv(days=260, start_price=68.0, drift=0.0012, seed=33),
    }
    scan_df = scan_watchlist(["2330", "0050", "00685L"], custom_price_map=mock_map)
    assert len(scan_df) == 3
    assert "綜合分數" in scan_df.columns and "台版K" in scan_df.columns

    xlsx_bytes = dataframe_to_excel_bytes(scan_df, sheet_name="測試報表", include_plain_sheets=True)
    wb = openpyxl.load_workbook(BytesIO(xlsx_bytes))
    assert wb.sheetnames == ["白話選股總覽", "完整量化數據", "名詞白話小抄"]
    ws = wb["完整量化數據"]
    assert ws.max_row == 4 and ws.max_column == len(scan_df.columns)
    assert wb["白話選股總覽"].max_row == 4

    opt_df = grid_search_optimize(
        ohlcv=mock_map["2330"],
        symbol="2330",
        strategy_id="ma_trend",
        base_cfg=BacktestConfig(),
        stop_losses=[0.05, 0.10],
        take_profits=[0.20],
        ma_shorts=[5],
        ma_mids=[20],
    )
    assert len(opt_df) == 2
    print("[PASS] test_scanner_excel_and_optimizer")


def test_high_price_odd_lot_and_cooldown() -> None:
    dates = pd.bdate_range("2025-03-03", periods=10)
    # 模擬高價股（1,200 元，1 整張需 120 萬 > 預設 100 萬資金），驗證自動切換零股與停損冷卻期
    df = pd.DataFrame(
        {
            "Open":  [1200, 1200, 1210, 1080, 1090, 1100, 1110, 1120, 1130, 1140],
            "High":  [1210, 1210, 1220, 1090, 1100, 1110, 1120, 1130, 1140, 1150],
            "Low":   [1190, 1190, 1200, 1070, 1080, 1090, 1100, 1110, 1120, 1130],
            "Close": [1200, 1200, 1215, 1080, 1095, 1105, 1115, 1125, 1135, 1145],
            "Volume":[2e6] * 10,
        },
        index=dates,
    )
    # 連續發出買進訊號，Day 2 開盤買進(零股)，Day 3 跳空停損，冷卻 3 日內不得立刻回買
    sig = pd.Series(1, index=dates, dtype=int)
    cfg = BacktestConfig(
        initial_capital=1_000_000.0,
        lot_size=1000,
        auto_odd_lot_fallback=True,
        stop_loss_pct=0.08,
        take_profit_pct=0.0,
        trailing_stop_pct=0.0,
        cooldown_days=3,
        cost=CostConfig(commission_discount=0.28, slippage_bps=0.0),
    )
    res = run_backtest(df, sig, symbol="2330", strategy_id="ma_trend", cfg=cfg)
    assert res.metrics["used_odd_lot_fallback"] is True
    assert len(res.trades_df) == 1
    assert res.trades_df.iloc[0]["出場原因"] == "跳空停損"
    # Day 3 停損 -> Day 3,4,5 冷卻消耗 -> 最早 Day 7 才允許再度開盤進場
    assert res.equity_df["Position"].iloc[4] == 0
    assert res.equity_df["Position"].iloc[5] == 0
    assert res.equity_df["Position"].iloc[6] == 0
    print("[PASS] test_high_price_odd_lot_and_cooldown")


def test_scanner_failed_tracking_and_cli_offline() -> None:
    mock_map = {"2330": generate_synthetic_ohlcv(days=120, start_price=900.0, seed=5)}
    failed: list[str] = []
    df = scan_watchlist(["2330", "9999"], custom_price_map=mock_map, failed_out=failed)
    assert len(df) == 1 and failed == ["9999"]
    rc = cli_runner.main(["--mode", "all", "--symbols", "2330,0050", "--symbol", "2330", "--years", "1", "--offline"])
    assert rc == 0
    print("[PASS] test_scanner_failed_tracking_and_cli_offline")


def test_price_limits_and_market_filter() -> None:
    dates = pd.bdate_range("2025-04-01", periods=10)
    # Day 2 開盤鎖漲停 (+9.9%) -> 買不到；Day 4 正常進場；Day 6 一字鎖跌停 (-9.9%, O==L) -> 延後至 Day 7 才賣出
    df = pd.DataFrame(
        {
            "Open":  [100.0, 100.0, 109.9, 105.0, 104.0, 104.0,  93.7,  92.0,  93.0,  94.0],
            "High":  [101.0, 101.0, 109.9, 106.0, 105.0, 105.0,  93.7,  93.0,  94.0,  95.0],
            "Low":   [ 99.0,  99.0, 109.9, 104.0, 103.0, 103.0,  93.7,  91.0,  92.0,  93.0],
            "Close": [100.0, 100.0, 109.9, 105.0, 104.0, 104.0,  93.7,  92.5,  93.5,  94.5],
            "Volume":[1e6] * 10,
        },
        index=dates,
    )
    sig = pd.Series(0, index=dates, dtype=int)
    sig.iloc[1] = 1   # Day 2 鎖漲停 -> 被擋下
    sig.iloc[3] = 1   # Day 4 正常買進 104
    sig.iloc[5] = -1  # Day 6 鎖跌停 -> 延後至 Day 7 開盤 92 賣出
    cfg = BacktestConfig(
        initial_capital=1_000_000.0,
        stop_loss_pct=0.0,
        take_profit_pct=0.0,
        trailing_stop_pct=0.0,
        enforce_price_limits=True,
        cost=CostConfig(commission_discount=0.28, slippage_bps=0.0),
    )
    res = run_backtest(df, sig, symbol="2330", strategy_id="ma_trend", cfg=cfg)
    assert res.metrics["blocked_limit_up"] == 1
    assert res.metrics["delayed_limit_down"] >= 1
    assert len(res.trades_df) == 1
    assert res.trades_df.iloc[0]["進場日"] == dates[4].strftime("%Y-%m-%d")
    assert res.trades_df.iloc[0]["出場日"] == dates[7].strftime("%Y-%m-%d")

    # 測試大盤空頭濾網（大盤全程下跌低於均線 -> 應阻止所有開新倉）
    bear_dates = pd.bdate_range("2025-01-02", periods=90)
    stock_df = generate_synthetic_ohlcv(days=90, start_price=100.0, drift=0.002, seed=19)
    stock_df.index = bear_dates
    bear_taiex = pd.DataFrame(
        {"Close": np.linspace(22000.0, 17000.0, 90)},
        index=bear_dates,
    )
    always_buy = pd.Series(1, index=bear_dates, dtype=int)
    cfg_mf = BacktestConfig(use_market_filter=True, market_ma_window=20)
    res_mf = run_backtest(stock_df, always_buy, symbol="2330", strategy_id="ma_trend", cfg=cfg_mf, market_df=bear_taiex)
    assert res_mf.metrics["market_filter_active"] is True
    # 均線暖機後（第 20 天起）大盤在均線下方，不得再進場
    assert res_mf.equity_df["Position"].iloc[25:].sum() == 0
    print("[PASS] test_price_limits_and_market_filter")


def test_strategy_pk_and_walk_forward() -> None:
    df = generate_synthetic_ohlcv(days=360, start_price=150.0, drift=0.0007, seed=77)
    ind = compute_indicators(df)
    pk_df = compare_all_strategies(ind, symbol="0050", cfg=BacktestConfig())
    assert len(pk_df) == 6  # 5 大策略 + 1 買進持有基準
    assert "buy_hold" in set(pk_df["策略代號"])

    wf_df, wf_meta = walk_forward_optimize(
        ohlcv=df,
        symbol="0050",
        strategy_id="etf_range",
        base_cfg=BacktestConfig(),
        train_ratio=0.70,
        stop_losses=[0.05, 0.10],
        take_profits=[0.20],
        ma_shorts=[5],
        ma_mids=[20],
    )
    assert "error" not in wf_meta
    assert len(wf_df) == 2
    assert "穩健度評語" in wf_df.columns
    print("[PASS] test_strategy_pk_and_walk_forward")


def test_cache_clear_and_prune() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        ohlcv_dir = root / "ohlcv"
        ohlcv_dir.mkdir(parents=True)
        old_f = ohlcv_dir / "2330_3y_20250101.csv"
        newer_f = ohlcv_dir / "2330_3y_20251201.csv"
        old_f.write_text("old", encoding="utf-8")
        newer_f.write_text("newer", encoding="utf-8")
        # 設為 30 天前與 10 天前：應刪除最舊 1 份，但永遠保留最新 1 份作為離線備援
        now = time.time()
        os.utime(old_f, (now - 30 * 86400, now - 30 * 86400))
        os.utime(newer_f, (now - 10 * 86400, now - 10 * 86400))

        removed = prune_old_cache(keep_days=7, cache_root=root)
        assert removed == 1
        assert not old_f.exists() and newer_f.exists()

        # 測試 clear_today_cache 只清除今日檔案
        from data_loader import _today_tag
        today_f = ohlcv_dir / f"2330_3y_{_today_tag()}.csv"
        today_f.write_text("today", encoding="utf-8")
        cleared = clear_today_cache(cache_root=root)
        assert cleared == 1
        assert not today_f.exists() and newer_f.exists()
    print("[PASS] test_cache_clear_and_prune")


def test_cli_parser() -> None:
    parser = cli_runner.build_parser()
    help_text = parser.format_help()
    assert "8%" in help_text and "25%" in help_text
    args = parser.parse_args(["--mode", "scan", "--symbols", "2330,0050"])
    assert args.mode == "scan" and args.symbols == "2330,0050"
    print("[PASS] test_cli_parser")


def main() -> int:
    test_ohlcv_cleaning()
    test_taiwan_kd_exactness()
    test_zero_lookahead_bias()
    test_taiwan_costs_and_tax()
    test_backtest_t1_and_gap_stoploss()
    test_scanner_excel_and_optimizer()
    test_high_price_odd_lot_and_cooldown()
    test_scanner_failed_tracking_and_cli_offline()
    test_price_limits_and_market_filter()
    test_strategy_pk_and_walk_forward()
    test_cache_clear_and_prune()
    test_cli_parser()
    print("\nALL 12 QUANT UNIT TESTS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
