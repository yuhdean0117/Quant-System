"""台股資料載入與本機快取層（data_loader）。

穩定性與資料正確性強化設計：
1. 歷史還原價量（yfinance）：
   - 採 `period=f"{years}y"` 與 `auto_adjust=True`，自動還原除權息與股票分割，且不受本機時鐘偏差影響。
   - 動態偵測 MultiIndex 價格欄位層級，完全相容新舊版 `yfinance`。
   - 嚴格處理停牌缺值（ffill）、非正值、±Inf 與 High/Low 倒掛，並保留本地日快取與歷史舊快取離線備援。
2. 證交所（TWSE）＋ 櫃買中心（TPEx）OpenAPI：
   - 同時整合上市（`BWIBBU_ALL`）與上櫃（`tpex_mainboard_peratio_analysis`）之本益比、淨值比與殖利率。
   - 三大法人 `T86` 採「當日彙整快取＋連續網路異常 2 次即早退降級」機制，徹底杜絕無網／API 維護時的長時卡頓。
"""

from __future__ import annotations

from datetime import datetime, timedelta
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
import yfinance as yf

from config import CACHE_DIR, FALLBACK_NAMES, TZ_TW, clean_tw_code, is_etf_symbol

HTTP_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0.0.0 Safari/537.36"
    )
}


def _build_http_session() -> requests.Session:
    session = requests.Session()
    session.headers.update(HTTP_HEADERS)
    retry = Retry(
        total=2,
        backoff_factor=0.3,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"],
    )
    adapter = HTTPAdapter(max_retries=retry)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    return session


_HTTP = _build_http_session()
_PRUNED_ONCE = False


def _today_tag() -> str:
    return datetime.now(TZ_TW).strftime("%Y%m%d")


def prune_old_cache(keep_days: int = 7, cache_root: Path | None = None) -> int:
    """清理超過 keep_days 天的舊快取檔，同時每檔／每類永遠保留最新 1 份作為離線備援。"""
    root = cache_root or CACHE_DIR
    if not root.is_dir():
        return 0
    cutoff_ts = time.time() - max(1, int(keep_days)) * 86400
    removed = 0

    # 1) ohlcv 子目錄：依標的群組（如 2330_3y / TAIEX_3y）永遠保留最新 1 份
    ohlcv_dir = root / "ohlcv"
    if ohlcv_dir.is_dir():
        groups: dict[str, list[Path]] = {}
        for p in ohlcv_dir.glob("*.csv"):
            parts = p.stem.split("_")
            grp = "_".join(parts[:-1]) if len(parts) >= 2 else p.stem
            groups.setdefault(grp, []).append(p)
        for files in groups.values():
            files.sort(key=lambda x: x.stat().st_mtime, reverse=True)
            for old_f in files[1:]:
                if old_f.stat().st_mtime < cutoff_ts:
                    try:
                        old_f.unlink()
                        removed += 1
                    except Exception:
                        pass

    # 2) t86 單日與根目錄彙整快取：依前綴群組保留最新 1 份
    for folder, patterns in (
        (root / "t86", ("t86_*.csv",)),
        (root, ("tw_fundamentals_*.csv", "tw_names_*.json", "t86_summary_*.csv")),
    ):
        if not folder.is_dir():
            continue
        for pat in patterns:
            files = sorted(folder.glob(pat), key=lambda x: x.stat().st_mtime, reverse=True)
            for old_f in files[1:]:
                if old_f.stat().st_mtime < cutoff_ts:
                    try:
                        old_f.unlink()
                        removed += 1
                    except Exception:
                        pass
    return removed


def clear_today_cache(cache_root: Path | None = None) -> int:
    """清除今日日期標記的快取檔（保留歷史舊快取作為離線備援），讓下一輪查詢重新抓取最新資料。"""
    root = cache_root or CACHE_DIR
    if not root.is_dir():
        return 0
    tag = _today_tag()
    removed = 0
    for p in root.rglob(f"*{tag}.*"):
        if p.is_file():
            try:
                p.unlink()
                removed += 1
            except Exception:
                pass
    return removed


def _ensure_cache_dir() -> Path:
    global _PRUNED_ONCE
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if not _PRUNED_ONCE:
        _PRUNED_ONCE = True
        try:
            prune_old_cache(keep_days=7)
        except Exception:
            pass
    return CACHE_DIR


def _parse_float(val: Any) -> float:
    """安全轉換含逗號、減號或空字串的台股數值欄位。"""
    if val is None:
        return float("nan")
    s = str(val).strip().replace(",", "").replace("%", "")
    if s in ("", "-", "--", "N/A", "nan", "None"):
        return float("nan")
    try:
        v = float(s)
        return float("nan") if not np.isfinite(v) else v
    except ValueError:
        return float("nan")


# =============================================================================
# 1. 歷史還原價量（OHLCV）抓取、清理與快取
# =============================================================================
def clean_ohlcv_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """標準化並清理歷史還原價量 DataFrame（自動相容任意層級 MultiIndex）。"""
    if df is None or df.empty:
        return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])

    out = df.copy()
    if isinstance(out.columns, pd.MultiIndex):
        price_keys = {"open", "high", "low", "close", "adj close", "volume"}
        lvl0 = [str(c[0]).strip().lower() for c in out.columns]
        lvl1 = [str(c[1]).strip().lower() for c in out.columns] if out.columns.nlevels > 1 else []
        if any(k in price_keys for k in lvl0):
            out.columns = [str(c[0]).strip().title() for c in out.columns]
        elif any(k in price_keys for k in lvl1):
            out.columns = [str(c[1]).strip().title() for c in out.columns]
        else:
            out.columns = [str(c[0]).strip().title() for c in out.columns]
    else:
        out.columns = [str(col).strip().title() for col in out.columns]

    # 避免同時存在 Close 與 Adj Close 造成重複欄位
    if "Close" not in out.columns and "Adj Close" in out.columns:
        out = out.rename(columns={"Adj Close": "Close"})
    out = out.loc[:, ~out.columns.duplicated(keep="first")]

    required = ["Open", "High", "Low", "Close", "Volume"]
    for col in required:
        if col not in out.columns:
            out[col] = np.nan

    out = out[required].copy()
    out.index = pd.to_datetime(out.index, errors="coerce")
    out = out[~out.index.isna()]
    if getattr(out.index, "tz", None) is not None:
        out.index = out.index.tz_localize(None)
    out = out[~out.index.duplicated(keep="last")].sort_index()

    for col in ["Open", "High", "Low", "Close"]:
        out[col] = pd.to_numeric(out[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        out.loc[out[col] <= 0, col] = np.nan
    out["Volume"] = (
        pd.to_numeric(out["Volume"], errors="coerce")
        .replace([np.inf, -np.inf], np.nan)
        .fillna(0.0)
        .clip(lower=0.0)
    )

    out["Close"] = out["Close"].ffill()
    out = out.dropna(subset=["Close"])
    for col in ["Open", "High", "Low"]:
        out[col] = out[col].fillna(out["Close"])

    out["High"] = out[["High", "Open", "Close"]].max(axis=1)
    out["Low"] = out[["Low", "Open", "Close"]].min(axis=1)
    out.index.name = "Date"
    return out


def fetch_price_history(
    symbol: str,
    years: int = 3,
    force_refresh: bool = False,
) -> tuple[pd.DataFrame, str]:
    """抓取並快取單檔台股／ETF 還原日線價量（自動處理除權息、分割與上市/上櫃辨識）。"""
    code = clean_tw_code(symbol)
    safe_years = max(1, min(10, int(years)))
    cache_root = _ensure_cache_dir() / "ohlcv"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file = cache_root / f"{code}_{safe_years}y_{_today_tag()}.csv"
    meta_file = cache_root / f"{code}_meta.json"

    if not force_refresh and cache_file.is_file():
        try:
            cached = pd.read_csv(cache_file, index_col="Date", parse_dates=True)
            market = "TWSE"
            if meta_file.is_file():
                market = json.loads(meta_file.read_text(encoding="utf-8")).get("market", "TWSE")
            cleaned = clean_ohlcv_dataframe(cached)
            if not cleaned.empty:
                return cleaned, market
        except Exception:
            pass

    preferred_order = [(".TW", "TWSE"), (".TWO", "TPEx")]
    if meta_file.is_file():
        try:
            saved_mkt = json.loads(meta_file.read_text(encoding="utf-8")).get("market")
            if saved_mkt == "TPEx":
                preferred_order = [(".TWO", "TPEx"), (".TW", "TWSE")]
        except Exception:
            pass

    # 使用執行緒安全的 yf.Ticker().history()（避免 yf.download 併發共用全域 _DFS 導致偶發空表）
    # 第一輪依序嘗試 .TW / .TWO，若因瞬斷皆無資料則停 0.4 秒自動重試第二輪
    period_str = f"{safe_years}y"
    for attempt in range(2):
        for suffix, market_tag in preferred_order:
            ticker = f"{code}{suffix}"
            try:
                raw = yf.Ticker(ticker).history(
                    period=period_str,
                    auto_adjust=True,
                    actions=False,
                    timeout=12,
                )
                cleaned = clean_ohlcv_dataframe(raw)
                if len(cleaned) >= 15:
                    try:
                        cleaned.to_csv(cache_file, encoding="utf-8")
                        meta_file.write_text(
                            json.dumps({"code": code, "market": market_tag, "updated": _today_tag()}),
                            encoding="utf-8",
                        )
                    except Exception:
                        pass
                    return cleaned, market_tag
            except Exception:
                continue
        if attempt == 0:
            time.sleep(0.4)

    # 離線或限流備援：載入最近一份舊快取
    old_files = sorted(cache_root.glob(f"{code}_*.csv"), reverse=True)
    for old_f in old_files:
        try:
            cached = pd.read_csv(old_f, index_col="Date", parse_dates=True)
            cleaned = clean_ohlcv_dataframe(cached)
            if not cleaned.empty:
                return cleaned, "CACHED"
        except Exception:
            continue

    return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"]), "UNKNOWN"


def fetch_taiex_history(years: int = 3, force_refresh: bool = False) -> pd.DataFrame:
    """抓取台灣加權股價指數（^TWII）歷史日線，供大盤多空濾網使用（附本機日快取與舊檔備援）。"""
    safe_years = max(1, min(10, int(years)))
    cache_root = _ensure_cache_dir() / "ohlcv"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file = cache_root / f"TAIEX_{safe_years}y_{_today_tag()}.csv"

    if not force_refresh and cache_file.is_file():
        try:
            cached = pd.read_csv(cache_file, index_col="Date", parse_dates=True)
            cleaned = clean_ohlcv_dataframe(cached)
            if not cleaned.empty:
                return cleaned
        except Exception:
            pass

    for attempt in range(2):
        try:
            raw = yf.Ticker("^TWII").history(
                period=f"{safe_years}y",
                auto_adjust=True,
                actions=False,
                timeout=12,
            )
            cleaned = clean_ohlcv_dataframe(raw)
            if len(cleaned) >= 20:
                try:
                    cleaned.to_csv(cache_file, encoding="utf-8")
                except Exception:
                    pass
                return cleaned
        except Exception:
            pass
        if attempt == 0:
            time.sleep(0.35)

    old_files = sorted(cache_root.glob("TAIEX_*.csv"), reverse=True)
    for old_f in old_files:
        try:
            cached = pd.read_csv(old_f, index_col="Date", parse_dates=True)
            cleaned = clean_ohlcv_dataframe(cached)
            if not cleaned.empty:
                return cleaned
        except Exception:
            continue
    return pd.DataFrame(columns=["Open", "High", "Low", "Close", "Volume"])


# =============================================================================
# 2. 證交所（TWSE）＋ 櫃買中心（TPEx）基本面（PE / PB / 殖利率）與名稱快照
# =============================================================================
def fetch_twse_fundamentals(force_refresh: bool = False) -> pd.DataFrame:
    """抓取上市（TWSE）與上櫃（TPEx）全市場本益比、淨值比與現金殖利率，附當日快取。"""
    cache_file = _ensure_cache_dir() / f"tw_fundamentals_{_today_tag()}.csv"
    if not force_refresh and cache_file.is_file():
        try:
            return pd.read_csv(cache_file, dtype={"code": str})
        except Exception:
            pass

    parsed: list[dict[str, Any]] = []

    # 2A. 證交所上市 BWIBBU_ALL
    try:
        resp = _HTTP.get("https://openapi.twse.com.tw/v1/exchangeReport/BWIBBU_ALL", timeout=10)
        resp.raise_for_status()
        for r in resp.json():
            code = clean_tw_code(r.get("Code", ""))
            if not code:
                continue
            parsed.append(
                {
                    "code": code,
                    "name": str(r.get("Name", "")).strip(),
                    "pe": _parse_float(r.get("PEratio")),
                    "dividend_yield": _parse_float(r.get("DividendYield")),
                    "pb": _parse_float(r.get("PBratio")),
                }
            )
    except Exception:
        pass

    # 2B. 櫃買中心上櫃本益比／殖利率／淨值比 OpenAPI
    try:
        resp2 = _HTTP.get(
            "https://www.tpex.org.tw/openapi/v1/tpex_mainboard_peratio_analysis",
            timeout=10,
        )
        resp2.raise_for_status()
        for r in resp2.json():
            code = clean_tw_code(r.get("SecuritiesCompanyCode", ""))
            if not code:
                continue
            parsed.append(
                {
                    "code": code,
                    "name": str(r.get("CompanyName", "")).strip(),
                    "pe": _parse_float(r.get("PriceEarningRatio")),
                    "dividend_yield": _parse_float(r.get("YieldRatio")),
                    "pb": _parse_float(r.get("PriceBookRatio")),
                }
            )
    except Exception:
        pass

    if parsed:
        df = pd.DataFrame(parsed).drop_duplicates(subset=["code"], keep="first")
        try:
            df.to_csv(cache_file, index=False, encoding="utf-8-sig")
        except Exception:
            pass
        return df

    old_files = sorted(_ensure_cache_dir().glob("tw_fundamentals_*.csv"), reverse=True)
    for f in old_files:
        try:
            return pd.read_csv(f, dtype={"code": str})
        except Exception:
            continue
    return pd.DataFrame(columns=["code", "name", "pe", "dividend_yield", "pb"])


def fetch_twse_stock_names(force_refresh: bool = False) -> dict[str, str]:
    """取得上市與上櫃股票／ETF 中文名稱字典（OpenAPI + 內建對照備援）。"""
    names = dict(FALLBACK_NAMES)
    cache_file = _ensure_cache_dir() / f"tw_names_{_today_tag()}.json"
    if not force_refresh and cache_file.is_file():
        try:
            names.update(json.loads(cache_file.read_text(encoding="utf-8")))
            return names
        except Exception:
            pass

    fetched: dict[str, str] = {}
    try:
        resp = _HTTP.get("https://openapi.twse.com.tw/v1/exchangeReport/STOCK_DAY_ALL", timeout=10)
        resp.raise_for_status()
        for r in resp.json():
            code = clean_tw_code(r.get("Code", ""))
            nm = str(r.get("Name", "")).strip()
            if code and nm:
                fetched[code] = nm
    except Exception:
        pass

    try:
        resp2 = _HTTP.get("https://www.tpex.org.tw/openapi/v1/tpex_mainboard_quotes", timeout=10)
        resp2.raise_for_status()
        for r in resp2.json():
            code = clean_tw_code(r.get("SecuritiesCompanyCode", ""))
            nm = str(r.get("CompanyName", "")).strip()
            if code and nm and code not in fetched:
                fetched[code] = nm
    except Exception:
        pass

    if fetched:
        names.update(fetched)
        try:
            cache_file.write_text(json.dumps(fetched, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return names


# =============================================================================
# 3. 證交所三大法人買賣超（T86：含當日彙整快取＋連續錯誤早退保護）
# =============================================================================
def _fetch_t86_single_day(date_str: str) -> tuple[pd.DataFrame, bool]:
    """抓取指定日期（YYYYMMDD）證交所三大法人買賣超（換算為張數）。

    回傳：`(df, network_error)`；若為休市日無資料，回傳 `(empty_df, False)`；
    若為連線失敗／逾時，回傳 `(empty_df, True)` 以觸發早退降級避免長時卡頓。
    """
    cache_root = _ensure_cache_dir() / "t86"
    cache_root.mkdir(parents=True, exist_ok=True)
    cache_file = cache_root / f"t86_{date_str}.csv"
    if cache_file.is_file():
        try:
            return pd.read_csv(cache_file, dtype={"code": str}), False
        except Exception:
            pass

    url = f"https://www.twse.com.tw/rwd/zh/fund/T86?date={date_str}&selectType=ALLBUT0999&response=json"
    try:
        resp = _HTTP.get(url, timeout=6)
        resp.raise_for_status()
        payload = resp.json()
        if payload.get("stat") != "OK" or not payload.get("data"):
            return pd.DataFrame(), False
        fields = [str(f).strip() for f in payload.get("fields", [])]
        data = payload["data"]

        def _find_col(keywords: list[str], fallback_idx: int) -> int:
            for idx, f in enumerate(fields):
                if all(k in f for k in keywords):
                    return idx
            return fallback_idx

        idx_code = 0
        idx_foreign = _find_col(["外陸資買賣超股數"], 4)
        idx_trust = _find_col(["投信買賣超股數"], 10)
        idx_dealer = _find_col(["自營商買賣超股數"], 11)
        idx_total = _find_col(["三大法人買賣超股數"], len(fields) - 1)

        rows = []
        for row in data:
            if len(row) <= max(idx_foreign, idx_trust, idx_total):
                continue
            code = clean_tw_code(row[idx_code])
            if not code:
                continue
            f_lots = _parse_float(row[idx_foreign]) / 1000.0
            t_lots = _parse_float(row[idx_trust]) / 1000.0
            d_lots = _parse_float(row[idx_dealer]) / 1000.0 if idx_dealer < len(row) else 0.0
            tot_lots = _parse_float(row[idx_total]) / 1000.0
            rows.append(
                {
                    "date": date_str,
                    "code": code,
                    "foreign_lots": round(0.0 if np.isnan(f_lots) else f_lots, 1),
                    "trust_lots": round(0.0 if np.isnan(t_lots) else t_lots, 1),
                    "dealer_lots": round(0.0 if np.isnan(d_lots) else d_lots, 1),
                    "inst_total_lots": round(0.0 if np.isnan(tot_lots) else tot_lots, 1),
                }
            )
        df = pd.DataFrame(rows)
        if not df.empty:
            try:
                df.to_csv(cache_file, index=False, encoding="utf-8")
            except Exception:
                pass
        return df, False
    except Exception:
        return pd.DataFrame(), True


def _fetch_tpex_institutional_latest() -> pd.DataFrame:
    """抓取櫃買中心（TPEx）最新交易日上櫃股票三大法人買賣超（換算為張數）。"""
    url = "https://www.tpex.org.tw/openapi/v1/tpex_3insti_daily_trading"
    try:
        resp = _HTTP.get(url, timeout=8)
        resp.raise_for_status()
        payload = resp.json()
        if not isinstance(payload, list) or not payload:
            return pd.DataFrame()

        rows = []
        for item in payload:
            if not isinstance(item, dict):
                continue
            code = clean_tw_code(
                item.get("SecuritiesCompanyCode")
                or item.get("Code")
                or item.get("代號")
                or ""
            )
            if not code:
                continue

            # 動態匹配櫃買中心常見欄位名稱（股數換算為張數）
            def _pick(cands: list[str]) -> float:
                for k in cands:
                    if k in item:
                        v = _parse_float(item.get(k))
                        if not np.isnan(v):
                            return v / 1000.0
                return 0.0

            f_lots = _pick(["ForeignInvestorsDifference", "ForeignInvestorNetBuySell", "ForeignTotalNetBuySell", "外資及陸資(不含外資自營商)-買賣超股數"])
            t_lots = _pick(["InvestmentTrustDifference", "InvestmentTrustNetBuySell", "投信-買賣超股數"])
            d_lots = _pick(["DealerDifference", "DealerNetBuySell", "自營商-買賣超股數"])
            tot_lots = _pick(["TotalDifference", "ThreeInstitutionalInvestorsNetBuySell", "三大法人買賣超股數合計"])
            if tot_lots == 0.0 and (f_lots != 0.0 or t_lots != 0.0 or d_lots != 0.0):
                tot_lots = f_lots + t_lots + d_lots

            dt_str = str(item.get("Date") or _today_tag()).strip()
            rows.append(
                {
                    "code": code,
                    "chip_date": dt_str,
                    "foreign_lots": round(f_lots, 1),
                    "trust_lots": round(t_lots, 1),
                    "inst_total_lots": round(tot_lots, 1),
                    "inst_5d_lots": round(tot_lots, 1),
                    "foreign_streak": 1 if f_lots > 0 else 0,
                    "trust_streak": 1 if t_lots > 0 else 0,
                }
            )
        return pd.DataFrame(rows)
    except Exception:
        return pd.DataFrame()


def fetch_recent_institutional_chips(
    lookback_trading_days: int = 5,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """回溯最近 N 個交易日上市（T86）＋補齊上櫃（TPEx）三大法人買賣超，含當日彙整快取與異常早退。"""
    summary_cache = _ensure_cache_dir() / f"t86_summary_{lookback_trading_days}d_{_today_tag()}.csv"
    if not force_refresh and summary_cache.is_file():
        try:
            return pd.read_csv(summary_cache, dtype={"code": str})
        except Exception:
            pass

    collected: list[pd.DataFrame] = []
    cur = datetime.now(TZ_TW).date()
    checked = 0
    consecutive_net_err = 0

    while len(collected) < lookback_trading_days and checked < 14:
        if cur.weekday() < 5:
            ds = cur.strftime("%Y%m%d")
            day_df, net_err = _fetch_t86_single_day(ds)
            if net_err:
                consecutive_net_err += 1
                if consecutive_net_err >= 2:
                    break
            else:
                consecutive_net_err = 0
                if not day_df.empty:
                    collected.append(day_df)
                else:
                    time.sleep(0.08)
        cur -= timedelta(days=1)
        checked += 1

    rows = []
    existing_codes: set[str] = set()
    if collected:
        latest = collected[0].set_index("code")
        all_df = pd.concat(collected, ignore_index=True)
        sum_5d = all_df.groupby("code")["inst_total_lots"].sum()

        by_day = [d.set_index("code") for d in collected]
        for code, latest_row in latest.iterrows():
            f_streak = 0
            for d in by_day:
                if code in d.index and float(d.at[code, "foreign_lots"]) > 0:
                    f_streak += 1
                else:
                    break
            t_streak = 0
            for d in by_day:
                if code in d.index and float(d.at[code, "trust_lots"]) > 0:
                    t_streak += 1
                else:
                    break
            c_str = str(code)
            existing_codes.add(c_str)
            rows.append(
                {
                    "code": c_str,
                    "chip_date": str(latest_row["date"]),
                    "foreign_lots": float(latest_row["foreign_lots"]),
                    "trust_lots": float(latest_row["trust_lots"]),
                    "inst_total_lots": float(latest_row["inst_total_lots"]),
                    "inst_5d_lots": round(float(sum_5d.get(code, 0.0)), 1),
                    "foreign_streak": f_streak,
                    "trust_streak": t_streak,
                }
            )

    # 補齊上櫃（TPEx）三大法人買賣超
    tpex_df = _fetch_tpex_institutional_latest()
    if not tpex_df.empty:
        for tr in tpex_df.to_dict("records"):
            if tr["code"] not in existing_codes:
                rows.append(tr)
                existing_codes.add(tr["code"])

    if not rows:
        old_summaries = sorted(_ensure_cache_dir().glob("t86_summary_*.csv"), reverse=True)
        for old_f in old_summaries:
            try:
                return pd.read_csv(old_f, dtype={"code": str})
            except Exception:
                continue
        return pd.DataFrame(
            columns=[
                "code", "chip_date", "foreign_lots", "trust_lots",
                "inst_total_lots", "inst_5d_lots", "foreign_streak", "trust_streak",
            ]
        )

    out = pd.DataFrame(rows)
    if not out.empty:
        try:
            out.to_csv(summary_cache, index=False, encoding="utf-8")
        except Exception:
            pass
    return out


# =============================================================================
# 4. ETF 折溢價參考（證交所 MIS 公開即時／盤後資訊）
# =============================================================================
def fetch_etf_premium_discount(symbols: list[str]) -> dict[str, float]:
    """查詢台灣 ETF 預估折溢價幅度（%），無法取得時回傳空字典。"""
    etfs = [clean_tw_code(s) for s in symbols if is_etf_symbol(s)]
    if not etfs:
        return {}
    result: dict[str, float] = {}
    try:
        resp = _HTTP.get("https://mis.twse.com.tw/stock/data/all_etf.txt", timeout=8)
        resp.raise_for_status()
        payload = resp.json()
        etf_set = set(etfs)
        for group in payload.get("a1", []):
            for item in group.get("msgArray", []):
                code = clean_tw_code(item.get("a", ""))
                if code in etf_set:
                    prem = _parse_float(item.get("g"))
                    if not np.isnan(prem):
                        result[code] = round(prem, 2)
    except Exception:
        pass
    return result


# =============================================================================
# 5. 離線模擬資料產生器（供單元測試或無網路環境快速演練使用）
# =============================================================================
def generate_synthetic_ohlcv(
    days: int = 320,
    start_price: float = 100.0,
    drift: float = 0.0005,
    volatility: float = 0.018,
    seed: int = 42,
) -> pd.DataFrame:
    """產生結構完整的模擬台股日線 OHLCV（僅用於單元測試或離線示範）。"""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(end=datetime.now(TZ_TW).date(), periods=days)
    rets = rng.normal(drift, volatility, size=days)
    close = start_price * np.exp(np.cumsum(rets))
    open_p = np.roll(close, 1)
    open_p[0] = start_price
    open_p = open_p * (1.0 + rng.normal(0.0, volatility * 0.25, size=days))
    spread = np.abs(rng.normal(0.0, volatility * 0.6, size=days))
    high = np.maximum(open_p, close) * (1.0 + spread)
    low = np.minimum(open_p, close) * (1.0 - spread)
    vol = rng.integers(800_000, 12_000_000, size=days).astype(float)
    df = pd.DataFrame(
        {"Open": open_p, "High": high, "Low": low, "Close": close, "Volume": vol},
        index=dates,
    )
    df.index.name = "Date"
    return clean_ohlcv_dataframe(df)
