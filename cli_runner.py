"""台股量化投資系統 — 終端機排程執行入口（cli_runner）。

使用範例：
1. 盤後多因子選股掃描並輸出 CSV + Excel：
   python cli_runner.py --mode scan --preset "核心權值＋人氣 ETF（精選 20 檔）" --profile "全能多因子平衡"
2. 單檔策略歷史回測：
   python cli_runner.py --mode backtest --symbol 2330 --strategy ma_trend --years 3
3. 同時執行掃描與指定標的回測：
   python cli_runner.py --mode all --symbol 0050 --strategy etf_range
"""

from __future__ import annotations

import argparse
import sys

from backtester import BacktestConfig, run_backtest
from config import CostConfig, WATCHLIST_PRESETS, clean_tw_code, is_etf_symbol
from data_loader import fetch_price_history, generate_synthetic_ohlcv
from scanner import SCAN_PROFILES, export_report_files, scan_watchlist
from strategy_engine import STRATEGY_CATALOG, compute_indicators, generate_strategy_signals


def _ensure_utf8_console() -> None:
    """確保 Windows CMD (cp950) 輸出含 Emoji／中文報表時絕不發生 UnicodeEncodeError。"""
    for stream in (sys.stdout, sys.stderr):
        try:
            if hasattr(stream, "reconfigure"):
                stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def run_cli_scan(args: argparse.Namespace) -> int:
    if args.symbols:
        symbols = [clean_tw_code(s) for s in args.symbols.split(",") if s.strip()]
    else:
        symbols = WATCHLIST_PRESETS.get(args.preset, next(iter(WATCHLIST_PRESETS.values())))

    weights = SCAN_PROFILES.get(args.profile, next(iter(SCAN_PROFILES.values())))
    print(f"[掃描啟動] 標的數={len(symbols)}｜評分模式={args.profile}")

    def _on_progress(idx: int, total: int, code: str) -> None:
        print(f"  ({idx:02d}/{total:02d}) 完成掃描 {code}", flush=True)

    mock_map = None
    if args.offline:
        mock_map = {
            s: generate_synthetic_ohlcv(
                days=args.years * 245,
                start_price=45.0 if is_etf_symbol(s) else 120.0,
                seed=sum(ord(ch) for ch in s) % 997,
            )
            for s in symbols
        }

    failed_codes: list[str] = []
    df = scan_watchlist(
        symbols=symbols,
        weights=weights,
        years=args.years,
        include_chips=not args.no_chips,
        include_fundamentals=not args.no_fundamentals,
        force_refresh=args.refresh,
        progress_cb=_on_progress,
        custom_price_map=mock_map,
        failed_out=failed_codes,
    )
    if failed_codes:
        print(f"[提示] 以下代號無足夠資料已略過：{', '.join(failed_codes)}")
    if df.empty:
        print("[警告] 未取得任何有效掃描結果，請檢查網路或標的代號。")
        return 1

    csv_path, xlsx_path = export_report_files(df, prefix="tw_quant_scan")

    strong_cnt = int((df["綜合分數"] >= 74).sum())
    watch_cnt = int(((df["綜合分數"] >= 62) & (df["綜合分數"] < 74)).sum())
    cheap_cnt = int((df["60日位階%"] <= 25).sum())

    print("\n" + "=" * 72)
    print(f"📋 今日盤後白話重點摘要（共完成 {len(df)} 檔｜風格：{args.profile}）")
    print(f"   🟢 強力關注：{strong_cnt} 檔｜🟡 偏多觀察：{watch_cnt} 檔｜💰 近3月便宜區：{cheap_cnt} 檔")
    print("=" * 72)
    for rank, (_, r) in enumerate(df.head(10).iterrows(), start=1):
        print(
            f"  #{rank:02d} {r['代號']:6s} {r['名稱']}｜"
            f"收盤 {r['收盤價']:.2f} ({r['日漲跌%']:+.2f}%)｜"
            f"總分 {r['綜合分數']:.1f} {r['訊號等級']}"
        )
        print(
            f"      👉 價位：{r['價位高低']}｜冷熱：{r['冷熱狀態']}｜法人：{r['法人動向']}"
        )
        print(f"      💬 建議：{r['白話一句話建議']}")

    print("\n[報表已產出完成]")
    print(f"  Excel（推薦直接打開，第 1 頁即為白話總覽＋第 3 頁附名詞小抄）：{xlsx_path}")
    print(f"  CSV  （完整量化原始數據）                                      ：{csv_path}")
    return 0


def run_cli_backtest(args: argparse.Namespace) -> int:
    code = clean_tw_code(args.symbol)
    print(f"[回測啟動] 標的={code}｜策略={args.strategy} ({STRATEGY_CATALOG.get(args.strategy, '')})｜年數={args.years}")
    if args.offline:
        ohlcv = generate_synthetic_ohlcv(
            days=args.years * 245,
            start_price=45.0 if is_etf_symbol(code) else 120.0,
            seed=sum(ord(ch) for ch in code) % 997,
        )
        mkt = "模擬演練"
    else:
        ohlcv, mkt = fetch_price_history(code, years=args.years, force_refresh=args.refresh)
    if ohlcv.empty:
        print(f"[錯誤] 無法取得 {code} 歷史資料。")
        return 1

    ind = compute_indicators(ohlcv)
    sig = generate_strategy_signals(ind, strategy_id=args.strategy)
    cfg = BacktestConfig(
        initial_capital=args.capital,
        stop_loss_pct=args.stop_loss,
        take_profit_pct=args.take_profit,
        trailing_stop_pct=args.trailing_stop,
        cost=CostConfig(commission_discount=args.discount),
    )
    res = run_backtest(ind, sig, symbol=code, strategy_id=args.strategy, cfg=cfg)
    m = res.metrics
    if "error" in m:
        print(f"[錯誤] {m['error']}")
        return 1

    print(f"\n=== 回測績效摘要（{code}｜{mkt}｜{m['start_date']} ~ {m['end_date']}）===")
    print(f"  初始資金      : {m['initial_capital']:,.0f} 元")
    print(f"  期末權益      : {m['final_equity']:,.0f} 元")
    print(f"  總報酬率      : {m['total_return_pct']:+.2f}%（同期買進持有：{m['bh_return_pct']:+.2f}%）")
    print(f"  年化報酬 CAGR : {m['cagr_pct']:+.2f}%")
    print(f"  最大回撤 MDD  : {m['mdd_pct']:.2f}%")
    print(f"  夏普比率      : {m['sharpe']:.2f}")
    print(f"  交易次數/勝率 : {m['trade_count']} 筆 / {m['win_rate_pct']:.1f}%（獲利因子 {m['profit_factor']:.2f}）")
    print(f"  總手續費與稅  : {m['total_fees_taxes']:,.0f} 元（證交稅率 {m['tax_rate_pct']:.2f}%）")

    if not res.trades_df.empty:
        csv_path, xlsx_path = export_report_files(res.trades_df, prefix=f"bt_trades_{code}_{args.strategy}")
        print(f"\n[交易明細已輸出]\n  CSV  : {csv_path}\n  Excel: {xlsx_path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="台股個人量化投資系統 CLI 排程工具")
    p.add_argument("--mode", choices=["scan", "backtest", "all"], default="scan", help="執行模式")
    p.add_argument("--preset", default=next(iter(WATCHLIST_PRESETS.keys())), help="內建觀察清單名稱")
    p.add_argument("--symbols", default="", help="自訂逗號分隔代號（例如 2330,0050,00685L）")
    p.add_argument("--profile", default="全能多因子平衡", choices=list(SCAN_PROFILES.keys()), help="多因子評分權重模式")
    p.add_argument("--symbol", default="2330", help="回測標的代號")
    p.add_argument("--strategy", default="ma_trend", choices=list(STRATEGY_CATALOG.keys()), help="回測策略")
    p.add_argument("--years", type=int, default=3, help="歷史回測／掃描年數")
    p.add_argument("--capital", type=float, default=1_000_000.0, help="回測初始資金（台幣）")
    p.add_argument("--discount", type=float, default=0.28, help="手續費折讓（0.28 = 2.8折）")
    p.add_argument("--stop-loss", type=float, default=0.08, help="固定停損比例（0.08 = 8%%）")
    p.add_argument("--take-profit", type=float, default=0.25, help="固定停利比例（0.25 = 25%%）")
    p.add_argument("--trailing-stop", type=float, default=0.10, help="移動停利比例（0.10 = 10%%）")
    p.add_argument("--no-chips", action="store_true", help="略過證交所三大法人籌碼抓取")
    p.add_argument("--no-fundamentals", action="store_true", help="略過證交所基本面抓取")
    p.add_argument("--refresh", action="store_true", help="忽略今日快取強制重新下載")
    p.add_argument("--offline", action="store_true", help="使用離線模擬資料測試流程")
    return p


def main(argv: list[str] | None = None) -> int:
    _ensure_utf8_console()
    args = build_parser().parse_args(argv)
    rc = 0
    try:
        if args.mode in ("scan", "all"):
            rc |= run_cli_scan(args)
        if args.mode in ("backtest", "all"):
            rc |= run_cli_backtest(args)
    except KeyboardInterrupt:
        print("\n[中斷] 使用者手動取消執行。")
        return 130
    except Exception as exc:
        print(f"[嚴重錯誤] 執行失敗：{exc}")
        return 1
    return rc


if __name__ == "__main__":
    sys.exit(main())
