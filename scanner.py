"""盤後選股掃描與結構化報表匯出器（scanner）。

支援：
- 多因子掃描（技術動能、三大法人籌碼、量能突破、PE/PB/殖利率基本面、ETF 區間位階與折溢價）
- 四大選股視角預設權重：全能平衡、波段趨勢動能、存股高殖利率、ETF／短線區間
- 結構化匯出 CSV（UTF-8 BOM，Excel 開中文不亂碼）與格式化 Excel（自動欄寬、凍結窗格、標題底色）
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from io import BytesIO
from pathlib import Path
from typing import Callable

import numpy as np
import openpyxl
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
import pandas as pd

from config import OUTPUT_DIR, TZ_TW, clean_tw_code, is_etf_symbol
from data_loader import (
    fetch_etf_premium_discount,
    fetch_price_history,
    fetch_recent_institutional_chips,
    fetch_twse_fundamentals,
    fetch_twse_stock_names,
)
from strategy_engine import FactorWeights, IndicatorParams, compute_indicators, score_latest_snapshot

SCAN_PROFILES: dict[str, FactorWeights] = {
    "全能多因子平衡": FactorWeights(technical=30, chips=20, volume=15, fundamental=20, etf_range=15),
    "波段趨勢＋法人動能": FactorWeights(technical=40, chips=30, volume=20, fundamental=5, etf_range=5),
    "長線存股＋高殖利率": FactorWeights(technical=15, chips=15, volume=5, fundamental=50, etf_range=15),
    "短線／ETF 區間低買": FactorWeights(technical=25, chips=10, volume=15, fundamental=5, etf_range=45),
}


def scan_watchlist(
    symbols: list[str],
    weights: FactorWeights | None = None,
    years: int = 1,
    include_chips: bool = True,
    include_fundamentals: bool = True,
    force_refresh: bool = False,
    progress_cb: Callable[[int, int, str], None] | None = None,
    custom_price_map: dict[str, pd.DataFrame] | None = None,
    failed_out: list[str] | None = None,
    max_workers: int = 3,
) -> pd.DataFrame:
    """掃描指定台股／ETF 清單並輸出依綜合分數排序之結構化選股報表。

    - 支援溫和 4 執行緒併發加速歷史價量載入。
    - 若提供 `failed_out` 清單，會記錄資料不足或抓取失敗的代號供介面提示。
    """
    codes = list(dict.fromkeys(clean_tw_code(s) for s in symbols if clean_tw_code(s)))
    if not codes:
        return pd.DataFrame()

    use_live = custom_price_map is None
    names_map = fetch_twse_stock_names(force_refresh=force_refresh) if use_live else {}
    fund_df = fetch_twse_fundamentals(force_refresh=force_refresh) if (use_live and include_fundamentals) else pd.DataFrame()
    chip_df = (
        fetch_recent_institutional_chips(lookback_trading_days=5, force_refresh=force_refresh)
        if (use_live and include_chips)
        else pd.DataFrame()
    )
    etf_prem_map = fetch_etf_premium_discount(codes) if use_live else {}

    fund_idx = fund_df.set_index("code") if (not fund_df.empty and "code" in fund_df.columns) else pd.DataFrame()
    chip_idx = chip_df.set_index("code") if (not chip_df.empty and "code" in chip_df.columns) else pd.DataFrame()

    # 併發抓取歷史價量（離線注入模式則直接取用）
    fetched_map: dict[str, tuple[pd.DataFrame, str]] = {}
    total = len(codes)
    if custom_price_map is not None:
        for idx, code in enumerate(codes, start=1):
            if progress_cb is not None:
                progress_cb(idx, total, code)
            if code in custom_price_map:
                fetched_map[code] = (custom_price_map[code], "MOCK")
    else:
        workers = max(1, min(int(max_workers), len(codes)))
        done_cnt = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            fut_map = {
                pool.submit(fetch_price_history, code, years, force_refresh): code
                for code in codes
            }
            for fut in as_completed(fut_map):
                code = fut_map[fut]
                done_cnt += 1
                try:
                    fetched_map[code] = fut.result()
                except Exception:
                    fetched_map[code] = (pd.DataFrame(), "ERROR")
                if progress_cb is not None:
                    progress_cb(done_cnt, total, code)

    rows = []
    for code in codes:
        ohlcv, market = fetched_map.get(code, (pd.DataFrame(), "UNKNOWN"))
        if ohlcv is None or len(ohlcv) < 25:
            if failed_out is not None:
                failed_out.append(code)
            continue

        ind = compute_indicators(ohlcv, IndicatorParams())
        etf_flag = is_etf_symbol(code)

        # 基本面欄位
        pe = pb = dy = float("nan")
        cname = names_map.get(code, code)
        if not fund_idx.empty and code in fund_idx.index:
            fr = fund_idx.loc[code]
            if isinstance(fr, pd.DataFrame):
                fr = fr.iloc[0]
            pe = float(fr["pe"]) if pd.notna(fr["pe"]) else float("nan")
            pb = float(fr["pb"]) if pd.notna(fr["pb"]) else float("nan")
            dy = float(fr["dividend_yield"]) if pd.notna(fr["dividend_yield"]) else float("nan")
            if str(fr.get("name", "")).strip():
                cname = str(fr["name"]).strip()

        # 籌碼面欄位
        f_lots = t_lots = inst_5d = float("nan")
        f_streak = t_streak = 0
        if not chip_idx.empty and code in chip_idx.index:
            cr = chip_idx.loc[code]
            if isinstance(cr, pd.DataFrame):
                cr = cr.iloc[0]
            f_lots = float(cr["foreign_lots"])
            t_lots = float(cr["trust_lots"])
            inst_5d = float(cr["inst_5d_lots"])
            f_streak = int(cr["foreign_streak"])
            t_streak = int(cr["trust_streak"])

        etf_prem = etf_prem_map.get(code, float("nan"))

        scored = score_latest_snapshot(
            ind_df=ind,
            is_etf=etf_flag,
            pe=pe,
            pb=pb,
            dividend_yield=dy,
            foreign_lots=f_lots,
            trust_lots=t_lots,
            inst_5d_lots=inst_5d,
            foreign_streak=f_streak,
            trust_streak=t_streak,
            etf_premium=etf_prem,
            weights=weights,
        )

        last_date = ind.index[-1].strftime("%Y-%m-%d")
        rows.append(
            {
                "代號": code,
                "名稱": cname,
                "類型": "ETF" if etf_flag else "股票",
                "市場": market,
                "資料日": last_date,
                "收盤價": scored["close"],
                "日漲跌%": scored["ret_1d"],
                "綜合分數": scored["total_score"],
                "訊號等級": scored["signal_label"],
                "價位高低": scored["price_level_zh"],
                "冷熱狀態": scored["kd_state_zh"],
                "法人動向": scored["chip_state_zh"],
                "白話一句話建議": scored["plain_advice"],
                "觸發特徵": scored["tags"],
                "台版K": scored["k"],
                "台版D": scored["d"],
                "RSI14": scored["rsi"],
                "量比": scored["vol_ratio"],
                "20日乖離%": scored["bias_20"],
                "60日位階%": scored["range_pos"],
                "殖利率%": round(dy, 2) if pd.notna(dy) else np.nan,
                "本益比PE": round(pe, 2) if pd.notna(pe) else np.nan,
                "淨值比PB": round(pb, 2) if pd.notna(pb) else np.nan,
                "法人5日(張)": round(inst_5d, 1) if pd.notna(inst_5d) else np.nan,
                "外資連買日": f_streak,
                "投信連買日": t_streak,
                "ETF折溢價%": etf_prem if pd.notna(etf_prem) else np.nan,
                "技術分": scored["tech_score"],
                "籌碼分": scored["chip_score"],
                "量能分": scored["vol_score"],
                "基本面分": scored["fund_score"],
                "區間分": scored["range_score"],
            }
        )

    if not rows:
        return pd.DataFrame()

    return (
        pd.DataFrame(rows)
        .sort_values(by=["綜合分數", "技術分"], ascending=[False, False])
        .reset_index(drop=True)
    )


def build_plain_summary_df(df: pd.DataFrame) -> pd.DataFrame:
    """從完整掃描結果抽出一般投資人一眼就懂的白話精簡總覽表。"""
    if df.empty:
        return df.copy()
    plain = pd.DataFrame()
    plain["排名"] = range(1, len(df) + 1)
    mapping = [
        ("代號", "代號"),
        ("名稱", "名稱"),
        ("類型", "類型"),
        ("收盤價", "收盤價"),
        ("日漲跌%", "今日漲跌%"),
        ("綜合分數", "總評分(0-100)"),
        ("訊號等級", "關注等級"),
        ("價位高低", "現在貴不貴(近3月)"),
        ("冷熱狀態", "短線冷熱(KD)"),
        ("法人動向", "法人買賣動向"),
        ("殖利率%", "現金殖利率%"),
        ("ETF折溢價%", "ETF折溢價%"),
        ("白話一句話建議", "白話一句話建議"),
    ]
    for src, dst in mapping:
        if src in df.columns:
            plain[dst] = df[src].values
    return plain


def _write_styled_sheet(
    ws: openpyxl.worksheet.worksheet.Worksheet,
    df: pd.DataFrame,
    highlight_signal_col: str | None = None,
) -> None:
    """將 DataFrame 寫入指定工作表並加上標題底色、自動欄寬、凍結首列與訊號列淡色提示。"""
    header_fill = PatternFill(start_color="1E3A8A", end_color="1E3A8A", fill_type="solid")
    header_font = Font(name="Microsoft JhengHei", size=11, bold=True, color="FFFFFF")
    body_font = Font(name="Microsoft JhengHei", size=10)
    green_fill = PatternFill(start_color="DCFCE7", end_color="DCFCE7", fill_type="solid")
    yellow_fill = PatternFill(start_color="FEF9C3", end_color="FEF9C3", fill_type="solid")
    red_fill = PatternFill(start_color="FEE2E2", end_color="FEE2E2", fill_type="solid")

    cols = list(df.columns)
    sig_idx = cols.index(highlight_signal_col) if (highlight_signal_col and highlight_signal_col in cols) else -1

    for col_idx, col_name in enumerate(cols, start=1):
        cell = ws.cell(row=1, column=col_idx, value=str(col_name))
        cell.fill = header_fill
        cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center")

    for r_idx, row in enumerate(df.itertuples(index=False), start=2):
        row_fill = None
        if sig_idx >= 0:
            sv = str(row[sig_idx])
            if "強力關注" in sv:
                row_fill = green_fill
            elif "偏多觀察" in sv:
                row_fill = yellow_fill
            elif "偏弱觀望" in sv:
                row_fill = red_fill

        for c_idx, val in enumerate(row, start=1):
            clean_val = None if (isinstance(val, float) and np.isnan(val)) else val
            cell = ws.cell(row=r_idx, column=c_idx, value=clean_val)
            cell.font = body_font
            if row_fill is not None:
                cell.fill = row_fill
            if isinstance(clean_val, (int, float)):
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif cols[c_idx - 1] in ("白話一句話建議", "說明", "怎麼判讀", "觸發特徵"):
                cell.alignment = Alignment(horizontal="left", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="center", vertical="center")

    ws.freeze_panes = "A2"
    ws.row_dimensions[1].height = 24
    for col_idx, col_name in enumerate(cols, start=1):
        max_w = sum(2 if ord(ch) > 127 else 1 for ch in str(col_name)) + 4
        for r_idx in range(2, len(df) + 2):
            v = ws.cell(row=r_idx, column=col_idx).value
            if v is not None:
                w = sum(2 if ord(ch) > 127 else 1 for ch in str(v)) + 3
                if w > max_w:
                    max_w = w
        ws.column_dimensions[get_column_letter(col_idx)].width = min(48, max(10, max_w))


def dataframe_to_excel_bytes(
    df: pd.DataFrame,
    sheet_name: str = "台股量化報表",
    include_plain_sheets: bool = False,
) -> bytes:
    """將 DataFrame 轉為格式化 Excel 位元組；選股掃描可自動產出三工作表（白話總覽＋完整數據＋白話小抄）。"""
    wb = openpyxl.Workbook()

    if include_plain_sheets and "白話一句話建議" in df.columns:
        ws_plain = wb.active
        ws_plain.title = "白話選股總覽"
        _write_styled_sheet(ws_plain, build_plain_summary_df(df), highlight_signal_col="關注等級")

        ws_full = wb.create_sheet(title="完整量化數據")
        _write_styled_sheet(ws_full, df, highlight_signal_col="訊號等級")

        ws_help = wb.create_sheet(title="名詞白話小抄")
        glossary_df = pd.DataFrame(
            [
                ("總評分(0-100)", "綜合趨勢、籌碼、成交量、殖利率與價位高低打出的分數", "74分以上為「🟢 強力關注」、62~73分為「🟡 偏多觀察」、48分以下先觀望"),
                ("現在貴不貴(近3月)", "用過去 60 個交易日的高低點看現在在幾樓", "「便宜低檔區(<=25%)」代表接近近3月地板價；「高檔警戒區」別亂追高"),
                ("短線冷熱(KD)", "台灣看盤軟體同款 KD(9,3,3) 溫度計", "「偏冷超賣」跌深易反彈、「剛轉強(KD金叉)」短線起漲、「偏熱過買」防拉回"),
                ("法人買賣動向", "近 5 個交易日外資、投信、自營商合計買賣超", "「法人積極買超」代表大資金持續進駐；上櫃股或部分 ETF 可能無此欄位"),
                ("現金殖利率%", "最新股利換算成現價的年配息率", "一般存股族常參考 4%～5% 以上，但仍需留意是否填息與業績穩定度"),
                ("ETF折溢價%", "ETF 市價相較真實淨值的差距", "正太多（> +1.5%）代表「買貴了（溢價）」，負的代表折價"),
                ("量比", "今日成交量 ÷ 過去 20 日平均成交量", "大於 1.5x 且上漲代表有資金放量推動；爆量下跌則需留意出貨"),
            ],
            columns=["欄位名詞", "白話意思", "怎麼判讀"],
        )
        _write_styled_sheet(ws_help, glossary_df)
    else:
        ws = wb.active
        ws.title = sheet_name[:31]
        _write_styled_sheet(ws, df)

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()


def export_report_files(df: pd.DataFrame, prefix: str = "tw_quant_scan") -> tuple[Path, Path]:
    """將掃描或回測報表同時存檔為 CSV（UTF-8 BOM）與格式化 Excel（.xlsx）。"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(TZ_TW).strftime("%Y%m%d_%H%M%S")
    csv_path = OUTPUT_DIR / f"{prefix}_{ts}.csv"
    xlsx_path = OUTPUT_DIR / f"{prefix}_{ts}.xlsx"

    is_scan = "白話一句話建議" in df.columns
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    xlsx_path.write_bytes(dataframe_to_excel_bytes(df, include_plain_sheets=is_scan))
    return csv_path, xlsx_path
