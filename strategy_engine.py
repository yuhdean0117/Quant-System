"""台股技術指標計算與多因子評分引擎（strategy_engine）。

嚴格遵守零未來函數（No Look-ahead Bias）原則：
- 所有指標僅依賴第 t 日及以前（<= t）之收盤、開高低與成交量。
- 內建精準「台版遞迴平滑 KD（9, 3, 3）」（與三竹／XQ／嘉實一致）。
- 支援五大因子標準化評分（技術動能、籌碼面、量能突破、基本面、ETF 區間位階）與四大策略訊號產生器。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class IndicatorParams:
    """可標準化調整的技術指標數學參數。"""

    ma_short: int = 5
    ma_mid: int = 20
    ma_long: int = 60
    ma_year: int = 240
    bb_window: int = 20
    bb_std: float = 2.0
    kd_n: int = 9
    kd_smooth_k: int = 3
    kd_smooth_d: int = 3
    rsi_window: int = 14
    vol_ma_window: int = 20
    range_window: int = 60


def compute_taiwan_kd(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    n: int = 9,
    smooth_k: int = 3,
    smooth_d: int = 3,
) -> tuple[pd.Series, pd.Series, pd.Series]:
    """計算台灣看盤軟體標準「遞迴平滑 KD（預設 9, 3, 3）」。

    公式：
    - RSV_t = (Close_t - Low_min_n) / (High_max_n - Low_min_n) * 100
    - K_0 = 50, D_0 = 50
    - K_t = ((smooth_k - 1) / smooth_k) * K_{t-1} + (1 / smooth_k) * RSV_t
    - D_t = ((smooth_d - 1) / smooth_d) * D_{t-1} + (1 / smooth_d) * K_t
    """
    low_n = low.rolling(window=n, min_periods=1).min()
    high_n = high.rolling(window=n, min_periods=1).max()
    denom = (high_n - low_n).replace(0.0, np.nan)
    rsv = ((close - low_n) / denom * 100.0).fillna(50.0).clip(0.0, 100.0)

    rsv_vals = rsv.to_numpy(dtype=float)
    k_vals = np.empty(len(rsv_vals), dtype=float)
    d_vals = np.empty(len(rsv_vals), dtype=float)

    alpha_k = 1.0 / float(smooth_k)
    alpha_d = 1.0 / float(smooth_d)
    prev_k = 50.0
    prev_d = 50.0

    for i, r_val in enumerate(rsv_vals):
        cur_k = (1.0 - alpha_k) * prev_k + alpha_k * r_val
        cur_d = (1.0 - alpha_d) * prev_d + alpha_d * cur_k
        k_vals[i] = cur_k
        d_vals[i] = cur_d
        prev_k = cur_k
        prev_d = cur_d

    return (
        pd.Series(rsv_vals, index=close.index, name="RSV"),
        pd.Series(k_vals, index=close.index, name="K"),
        pd.Series(d_vals, index=close.index, name="D"),
    )


def compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Wilder 平滑 RSI（無未來函數）。"""
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = (-delta).clip(lower=0.0)
    avg_gain = gain.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    avg_loss = loss.ewm(alpha=1.0 / window, adjust=False, min_periods=window).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0).clip(0.0, 100.0)


def compute_indicators(
    ohlcv: pd.DataFrame,
    params: IndicatorParams | None = None,
) -> pd.DataFrame:
    """為單檔日線 OHLCV 加上完整標準化技術指標（零未來函數）。"""
    p = params or IndicatorParams()
    df = ohlcv.copy()
    if df.empty:
        return df

    c = df["Close"]
    h = df["High"]
    l = df["Low"]
    v = df["Volume"]

    # 均線系統
    df["MA_S"] = c.rolling(p.ma_short, min_periods=p.ma_short).mean()
    df["MA_M"] = c.rolling(p.ma_mid, min_periods=p.ma_mid).mean()
    df["MA_L"] = c.rolling(p.ma_long, min_periods=p.ma_long).mean()
    df["MA_Y"] = c.rolling(p.ma_year, min_periods=min(p.ma_year, 120)).mean()

    # 布林通道（20 日均線 ± 2 倍母體/樣本標準差，採 ddof=0 與多數看盤軟體對齊）
    bb_mid = c.rolling(p.bb_window, min_periods=p.bb_window).mean()
    bb_std = c.rolling(p.bb_window, min_periods=p.bb_window).std(ddof=0)
    df["BB_Mid"] = bb_mid
    df["BB_Upper"] = bb_mid + p.bb_std * bb_std
    df["BB_Lower"] = bb_mid - p.bb_std * bb_std
    bb_span = (df["BB_Upper"] - df["BB_Lower"]).replace(0.0, np.nan)
    df["BB_PctB"] = ((c - df["BB_Lower"]) / bb_span).clip(-0.5, 1.5)
    df["BB_Width"] = (bb_span / bb_mid.replace(0.0, np.nan)) * 100.0

    # 台版遞迴平滑 KD 與 RSI
    df["RSV"], df["K"], df["D"] = compute_taiwan_kd(h, l, c, p.kd_n, p.kd_smooth_k, p.kd_smooth_d)
    df["RSI"] = compute_rsi(c, p.rsi_window)

    # 量能突破因子
    df["Vol_MA"] = v.rolling(p.vol_ma_window, min_periods=5).mean()
    df["Vol_Ratio"] = (v / df["Vol_MA"].replace(0.0, np.nan)).fillna(1.0)
    df["Ret_1d"] = c.pct_change() * 100.0
    df["Ret_20d"] = c.pct_change(20) * 100.0

    # 乖離率與區間位階（ETF 與短線區間交易核心因子）
    df["Bias_20"] = ((c - df["MA_M"]) / df["MA_M"].replace(0.0, np.nan)) * 100.0
    df["Bias_60"] = ((c - df["MA_L"]) / df["MA_L"].replace(0.0, np.nan)) * 100.0
    roll_low = l.rolling(p.range_window, min_periods=20).min()
    roll_high = h.rolling(p.range_window, min_periods=20).max()
    rng_span = (roll_high - roll_low).replace(0.0, np.nan)
    df["Range_Pos"] = ((c - roll_low) / rng_span * 100.0).clip(0.0, 100.0)

    # 均線多頭排列旗標 & 清除極端運算產生的 ±inf 防呆
    df["Bull_MA"] = (df["MA_S"] > df["MA_M"]) & (df["MA_M"] > df["MA_L"]) & (c > df["MA_S"])
    num_cols = df.select_dtypes(include=[np.number]).columns
    df[num_cols] = df[num_cols].replace([np.inf, -np.inf], np.nan)
    return df


# =============================================================================
# 四大標準化量化交易策略（產出 T 日收盤原始訊號：1=買進, -1=賣出, 0=觀望）
# 注意：實際成交將由 backtester 在 T+1 日開盤執行，嚴格杜絕未來函數！
# =============================================================================
STRATEGY_CATALOG: dict[str, str] = {
    "ma_trend": "波段趨勢：均線多頭排列＋量能確認",
    "kd_cross": "動能轉折：台版 KD 低檔黃金交叉／高檔死亡交叉",
    "bb_breakout": "突破順勢：布林通道上軌放量突破＋中軌防守",
    "etf_range": "區間操作：短線／ETF 低位階＋超賣買進、高位階獲利了結",
    "multi_factor": "綜合多因子：均線＋KD＋布林＋量能共振策略",
}


def generate_strategy_signals(
    ind_df: pd.DataFrame,
    strategy_id: str = "ma_trend",
    kd_buy_th: float = 35.0,
    kd_sell_th: float = 78.0,
    vol_ratio_th: float = 1.2,
    range_buy_pct: float = 25.0,
    range_sell_pct: float = 82.0,
) -> pd.Series:
    """依據明確數學規則產生 T 日收盤訊號序列（1=做多進場, -1=平倉出場, 0=無動作）。"""
    sig = pd.Series(0, index=ind_df.index, dtype=int, name="Signal")
    if len(ind_df) < 5:
        return sig

    c = ind_df["Close"]
    ma_s = ind_df["MA_S"]
    ma_m = ind_df["MA_M"]
    ma_l = ind_df["MA_L"]
    k = ind_df["K"]
    d = ind_df["D"]
    k_prev = k.shift(1)
    d_prev = d.shift(1)
    bb_up = ind_df["BB_Upper"]
    bb_mid = ind_df["BB_Mid"]
    bb_low = ind_df["BB_Lower"]
    vol_r = ind_df["Vol_Ratio"]
    rng_pos = ind_df["Range_Pos"]

    kd_golden = (k_prev <= d_prev) & (k > d)
    kd_death = (k_prev >= d_prev) & (k < d)

    if strategy_id == "ma_trend":
        # 進場：站上短均線、均線多頭排列、量比放大
        buy = (c > ma_s) & (ma_s > ma_m) & (ma_m > ma_l) & (vol_r >= vol_ratio_th)
        # 出場：收盤跌破月線（MA_M）或短均線下穿月線
        sell = (c < ma_m) | ((ma_s.shift(1) >= ma_m.shift(1)) & (ma_s < ma_m))

    elif strategy_id == "kd_cross":
        # 進場：低檔 KD 黃金交叉（K 值低於門檻且未嚴重空頭）
        buy = kd_golden & (k <= kd_buy_th + 15.0) & (k_prev <= kd_buy_th)
        # 出場：高檔 KD 死亡交叉
        sell = kd_death & (k_prev >= kd_sell_th)

    elif strategy_id == "bb_breakout":
        # 進場：放量突破布林上軌且站穩季線之上
        buy = (c > bb_up) & (c.shift(1) <= bb_up.shift(1)) & (vol_r >= vol_ratio_th) & (c > ma_l)
        # 出場：跌破布林中軌
        sell = c < bb_mid

    elif strategy_id == "etf_range":
        # 適合 ETF／正2 區間低買高賣：跌落區間低檔或觸布林下軌＋KD 止跌回升
        buy = ((rng_pos <= range_buy_pct) | (c <= bb_low * 1.01)) & (k > k_prev)
        # 出場：回到區間高位階且高檔轉弱
        sell = ((rng_pos >= range_sell_pct) & (k < k_prev)) | (c >= bb_up * 1.015)

    else:  # multi_factor 綜合共振
        score_buy = (
            (ma_s > ma_m).astype(int)
            + (c > ma_l).astype(int)
            + ((k > d) & (k < 75)).astype(int)
            + (vol_r >= vol_ratio_th).astype(int)
            + (c > bb_mid).astype(int)
        )
        buy = score_buy >= 4
        sell = ((c < ma_m) & (k < d)) | (kd_death & (k_prev >= 80))

    sig = sig.mask(buy.fillna(False), 1)
    sig = sig.mask(sell.fillna(False), -1)
    return sig


# =============================================================================
# 五大因子多維評分模型（0 ~ 100 分，供盤後全市場選股掃描排序）
# =============================================================================
@dataclass(frozen=True)
class FactorWeights:
    """五大策略因子權重（會自動正規化為總和 100%）。"""

    technical: float = 30.0
    chips: float = 20.0
    volume: float = 15.0
    fundamental: float = 20.0
    etf_range: float = 15.0


def score_latest_snapshot(
    ind_df: pd.DataFrame,
    is_etf: bool,
    pe: float = float("nan"),
    pb: float = float("nan"),
    dividend_yield: float = float("nan"),
    foreign_lots: float = float("nan"),
    trust_lots: float = float("nan"),
    inst_5d_lots: float = float("nan"),
    foreign_streak: int = 0,
    trust_streak: int = 0,
    etf_premium: float = float("nan"),
    weights: FactorWeights | None = None,
) -> dict[str, Any]:
    """對單檔標的最新收盤狀態進行 5 大因子標準化評分（各 0~100 分）並產出綜合分數與操作建議標籤。"""
    w = weights or FactorWeights()
    if ind_df.empty or len(ind_df) < 2:
        return {"total_score": 0.0, "signal_label": "資料不足"}

    row = ind_df.iloc[-1]
    prev = ind_df.iloc[-2]
    c = float(row["Close"])
    ma_s = float(row["MA_S"]) if pd.notna(row["MA_S"]) else c
    ma_m = float(row["MA_M"]) if pd.notna(row["MA_M"]) else c
    ma_l = float(row["MA_L"]) if pd.notna(row["MA_L"]) else c
    k = float(row["K"])
    d = float(row["D"])
    k_prev = float(prev["K"])
    d_prev = float(prev["D"])
    rsi = float(row["RSI"])
    vol_r = float(row["Vol_Ratio"])
    ret_1d = float(row["Ret_1d"]) if pd.notna(row["Ret_1d"]) else 0.0
    rng_pos = float(row["Range_Pos"]) if pd.notna(row["Range_Pos"]) else 50.0
    bias_20 = float(row["Bias_20"]) if pd.notna(row["Bias_20"]) else 0.0
    bb_pct = float(row["BB_PctB"]) if pd.notna(row["BB_PctB"]) else 0.5

    # 1. 技術動能分數 (0~100)
    tech = 35.0
    if c > ma_s:
        tech += 12.0
    if ma_s > ma_m:
        tech += 15.0
    if ma_m > ma_l:
        tech += 15.0
    if k_prev <= d_prev and k > d and k < 70:
        tech += 18.0  # 低中檔 KD 黃金交叉
    elif k > d and k < 80:
        tech += 8.0
    elif k > 85:
        tech -= 10.0  # 過熱警戒
    if 45 <= rsi <= 70:
        tech += 7.0
    elif rsi > 80:
        tech -= 8.0
    tech = float(np.clip(tech, 0.0, 100.0))

    # 2. 籌碼面分數 (0~100)
    if np.isnan(inst_5d_lots) and np.isnan(foreign_lots):
        chips = 50.0  # 無籌碼資料時採中性分，不誤殺上櫃或部分 ETF
    else:
        chips = 45.0
        if pd.notna(inst_5d_lots) and inst_5d_lots > 0:
            chips += min(25.0, np.log1p(inst_5d_lots) * 3.8)
        elif pd.notna(inst_5d_lots) and inst_5d_lots < 0:
            chips -= min(22.0, np.log1p(abs(inst_5d_lots)) * 3.2)
        chips += min(15.0, foreign_streak * 4.5)
        chips += min(15.0, trust_streak * 5.0)
        chips = float(np.clip(chips, 0.0, 100.0))

    # 3. 量能突破分數 (0~100)
    vol_score = 45.0
    if vol_r >= 2.0 and ret_1d > 0:
        vol_score = 95.0
    elif vol_r >= 1.4 and ret_1d >= 0:
        vol_score = 80.0
    elif vol_r >= 1.1 and ret_1d > 0:
        vol_score = 65.0
    elif vol_r >= 1.8 and ret_1d < -1.5:
        vol_score = 20.0  # 爆量長黑警示
    elif vol_r < 0.6:
        vol_score = 38.0
    vol_score = float(np.clip(vol_score, 0.0, 100.0))

    # 4. 基本面價值分數 (0~100；ETF 無 PE/PB 時以區間／技術中性補位)
    if is_etf and np.isnan(dividend_yield) and np.isnan(pe):
        fund = 60.0
    else:
        fund = 50.0
        if pd.notna(dividend_yield):
            if dividend_yield >= 6.0:
                fund += 28.0
            elif dividend_yield >= 4.0:
                fund += 18.0
            elif dividend_yield >= 2.5:
                fund += 8.0
        if pd.notna(pe) and pe > 0:
            if pe <= 15.0:
                fund += 18.0
            elif pe <= 22.0:
                fund += 8.0
            elif pe > 45.0:
                fund -= 12.0
        if pd.notna(pb) and pb > 0:
            if pb <= 1.5:
                fund += 10.0
            elif pb > 5.0:
                fund -= 6.0
        fund = float(np.clip(fund, 0.0, 100.0))

    # 5. ETF／短線區間位階與折溢價分數 (0~100；越接近安全低買區越高分)
    range_score = 50.0
    if rng_pos <= 25.0:
        range_score += 28.0  # 60 日低檔佈局區
    elif rng_pos <= 45.0:
        range_score += 14.0
    elif rng_pos >= 88.0:
        range_score -= 18.0  # 追高風險區
    if -6.0 <= bias_20 <= 2.5:
        range_score += 10.0
    elif bias_20 > 8.0:
        range_score -= 12.0
    if pd.notna(etf_premium):
        if etf_premium <= 0.0:
            range_score += 12.0  # 折價加分
        elif etf_premium > 1.5:
            range_score -= 22.0  # 大幅溢價警示
    range_score = float(np.clip(range_score, 0.0, 100.0))

    # 加權總分
    w_sum = max(1e-6, w.technical + w.chips + w.volume + w.fundamental + w.etf_range)
    total = (
        tech * w.technical
        + chips * w.chips
        + vol_score * w.volume
        + fund * w.fundamental
        + range_score * w.etf_range
    ) / w_sum

    # 訊號白話分類
    tags: list[str] = []
    if bool(row["Bull_MA"]):
        tags.append("均線多頭")
    if k_prev <= d_prev and k > d and k < 65:
        tags.append("KD金叉")
    if vol_r >= 1.5 and ret_1d > 0.5:
        tags.append("放量上攻")
    if rng_pos <= 25.0:
        tags.append("區間低檔")
    if pd.notna(dividend_yield) and dividend_yield >= 5.0:
        tags.append("高殖利率")
    if foreign_streak >= 3 or trust_streak >= 2:
        tags.append("法人連買")
    if pd.notna(etf_premium) and etf_premium > 1.5:
        tags.append("⚠️溢價偏高")
    if bb_pct > 1.0:
        tags.append("突破布林上軌")

    if total >= 74:
        sig_label = "🟢 強力關注"
    elif total >= 62:
        sig_label = "🟡 偏多觀察"
    elif total >= 48:
        sig_label = "⚪ 中性區間"
    else:
        sig_label = "🔴 偏弱觀望"

    # 白話狀態翻譯（給新手與盤後報表直接閱讀）
    if rng_pos <= 25.0:
        price_level_zh = "便宜低檔區"
    elif rng_pos <= 45.0:
        price_level_zh = "偏低可留意"
    elif rng_pos <= 75.0:
        price_level_zh = "中間合理區"
    elif rng_pos <= 88.0:
        price_level_zh = "偏高勿追"
    else:
        price_level_zh = "高檔警戒區"

    if k_prev <= d_prev and k > d and k < 65:
        kd_state_zh = "剛轉強(KD金叉)"
    elif k <= 25:
        kd_state_zh = "偏冷超賣(易反彈)"
    elif k >= 80:
        kd_state_zh = "偏熱過買(防拉回)"
    elif k > d:
        kd_state_zh = "偏多走強"
    else:
        kd_state_zh = "整理偏弱"

    if pd.isna(inst_5d_lots):
        chip_state_zh = "無法人資料"
    elif inst_5d_lots > 500 or foreign_streak >= 3 or trust_streak >= 2:
        chip_state_zh = "法人積極買超"
    elif inst_5d_lots > 0:
        chip_state_zh = "法人小幅買超"
    elif inst_5d_lots < -500:
        chip_state_zh = "法人明顯賣超"
    elif inst_5d_lots < 0:
        chip_state_zh = "法人小幅調節"
    else:
        chip_state_zh = "法人動向中性"

    advice_parts: list[str] = []
    if pd.notna(etf_premium) and etf_premium > 1.5:
        advice_parts.append(f"⚠️ETF溢價{etf_premium:+.2f}%買貴了，先別追")
    if bool(row["Bull_MA"]):
        advice_parts.append("趨勢往上")
    if rng_pos <= 25.0:
        advice_parts.append("落入近3月便宜區")
    elif rng_pos >= 88.0:
        advice_parts.append("位階偏高別追高")
    if k_prev <= d_prev and k > d and k < 65:
        advice_parts.append("短線剛轉強")
    elif k <= 25:
        advice_parts.append("短線跌深易反彈")
    elif k >= 82:
        advice_parts.append("短線過熱防震盪")
    if vol_r >= 1.5 and ret_1d > 0.5:
        advice_parts.append("有資金放量進場")
    if foreign_streak >= 3 or trust_streak >= 2:
        advice_parts.append("外資/投信連買")
    if pd.notna(dividend_yield) and dividend_yield >= 5.0:
        advice_parts.append(f"高息{dividend_yield:.1f}%具保護")

    if total >= 74:
        action_hint = "條件漂亮，可列優先觀察"
    elif total >= 62:
        action_hint = "偏多看待，可逢拉回留意"
    elif total >= 48:
        action_hint = "區間震盪，先放口袋觀察"
    else:
        action_hint = "走勢偏弱，先觀望不急進場"

    plain_advice = ("，".join(advice_parts[:3]) + "；" if advice_parts else "") + action_hint

    return {
        "total_score": round(total, 1),
        "tech_score": round(tech, 1),
        "chip_score": round(chips, 1),
        "vol_score": round(vol_score, 1),
        "fund_score": round(fund, 1),
        "range_score": round(range_score, 1),
        "signal_label": sig_label,
        "tags": " / ".join(tags) if tags else "一般波動",
        "price_level_zh": price_level_zh,
        "kd_state_zh": kd_state_zh,
        "chip_state_zh": chip_state_zh,
        "plain_advice": plain_advice,
        "close": round(c, 2),
        "ret_1d": round(ret_1d, 2),
        "k": round(k, 1),
        "d": round(d, 1),
        "rsi": round(rsi, 1),
        "vol_ratio": round(vol_r, 2),
        "bias_20": round(bias_20, 2),
        "range_pos": round(rng_pos, 1),
    }
