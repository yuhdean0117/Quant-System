"""台股個人量化投資系統 — Streamlit 1.69 互動戰情室（dashboard.py）。

雙視角介面設計（一鍵切換）：
- 🌱 初學者白話版：內建「📖 新手白話小抄」、精簡白話欄位、自動隱藏繁雜底層參數、
  並為每次掃描與回測自動產生「30 秒白話體檢結論」。
- 🎓 資深專業版：完整解鎖五大因子權重、滑價／手續費／冷卻日微調、28 欄完整量化數據、
  4 張 ECharts 專業圖表（淨值、水下回撤 MDD、均線布林、台版 KD）與 36 組參數網格最佳化。
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from backtester import (
    BacktestConfig,
    compare_all_strategies,
    grid_search_optimize,
    run_backtest,
    walk_forward_optimize,
)
from config import (
    CostConfig,
    FALLBACK_NAMES,
    WATCHLIST_PRESETS,
    clean_tw_code,
    get_system_version,
    is_etf_symbol,
)
from data_loader import fetch_price_history, fetch_taiex_history, generate_synthetic_ohlcv
from scanner import SCAN_PROFILES, dataframe_to_excel_bytes, scan_watchlist
from strategy_engine import (
    FactorWeights,
    IndicatorParams,
    STRATEGY_CATALOG,
    compute_indicators,
    generate_strategy_signals,
)

APP_VERSION = get_system_version()

st.set_page_config(
    page_title=f"台股個人量化戰情室｜v{APP_VERSION}",
    page_icon=":material/monitoring:",
    layout="wide",
)

BEGINNER_STRATEGY_LABELS: dict[str, str] = {
    "ma_trend": "順勢波段（短中長均線都在往上走才買，跌破月線就出場）",
    "kd_cross": "低檔轉強（冷熱指標 KD 在低檔黃金交叉買進、過熱賣出）",
    "bb_breakout": "強勢突破（放量衝破布林通道上緣追強、跌回中線防守）",
    "etf_range": "區間低買高賣（適合 ETF／正 2：跌到便宜區買、漲到高檔賣）",
    "multi_factor": "綜合把關（趨勢＋動能＋成交量多項同時達標才出手）",
}


# =============================================================================
# 快取資料存取與白話結論產生輔助
# =============================================================================
@st.cache_data(ttl=1800, show_spinner=False)
def _cached_price_history(symbol: str, years: int, force_key: int) -> tuple[pd.DataFrame, str]:
    _ = force_key
    return fetch_price_history(symbol, years=years, force_refresh=(force_key > 0))


@st.cache_data(ttl=1800, show_spinner=False)
def _cached_taiex_history(years: int, force_key: int) -> pd.DataFrame:
    _ = force_key
    return fetch_taiex_history(years=years, force_refresh=(force_key > 0))


def _load_symbol_data(symbol: str, years: int, offline_demo: bool, force_key: int) -> tuple[pd.DataFrame, str]:
    if offline_demo:
        seed = sum(ord(ch) for ch in clean_tw_code(symbol)) % 997 + years * 13
        base_p = 45.0 if is_etf_symbol(symbol) else 120.0
        return generate_synthetic_ohlcv(days=years * 245, start_price=base_p, seed=seed), "模擬演練"
    return _cached_price_history(symbol, years, force_key)


def _load_taiex_data(years: int, offline_demo: bool, force_key: int) -> pd.DataFrame:
    if offline_demo:
        return generate_synthetic_ohlcv(days=years * 245, start_price=21500.0, drift=0.0004, volatility=0.011, seed=888)
    return _cached_taiex_history(years, force_key)


def _build_beginner_backtest_summary(m: dict) -> str:
    """將量化回測數據轉譯為新手一看就懂的 30 秒白話體檢報告。"""
    tot = float(m["total_return_pct"])
    bh = float(m["bh_return_pct"])
    cagr = float(m["cagr_pct"])
    mdd = float(m["mdd_pct"])
    trades = int(m["trade_count"])
    win_rate = float(m["win_rate_pct"])

    diff = tot - bh
    if trades == 0:
        return (
            "這段期間策略**沒有觸發完整買賣**（條件設得比較嚴格，或剛買進還沒賣出）。"
            "建議換另一種策略（例如「區間低買高賣」或「低檔轉強」）再試一次！"
        )

    cmp_txt = (
        f"比「買著都不動（{bh:+.1f}%）」**多賺了 {diff:+.1f}%**，代表這套規則有幫上忙！"
        if diff > 1.0
        else (
            f"和「買著都不動（{bh:+.1f}%）」差不多，但可以觀察下方「最慘套牢幅度」有沒有幫你少跌一點。"
            if diff >= -3.0
            else f"表現落後「買著都不動（{bh:+.1f}%）」，代表這檔股票在這段期間可能更適合長抱或改用其他策略。"
        )
    )

    abs_mdd = abs(mdd)
    if abs_mdd <= 12:
        risk_txt = f"最慘曾從高點往下掉 **{mdd:.1f}%**，波動算**溫和穩健**，大多數人抱得住。"
    elif abs_mdd <= 22:
        risk_txt = f"最慘曾從高點往下掉 **{mdd:.1f}%**，屬於**中等波動**，進場前要先確認心臟能承受。"
    else:
        risk_txt = f"最慘曾從高點往下掉 **{mdd:.1f}%**，波動**偏刺激**，建議降低投入比例或收緊停損。"

    return (
        f"- **整體成績**：平均每年報酬約 **{cagr:+.1f}%**（總報酬 **{tot:+.1f}%**），{cmp_txt}\n"
        f"- **心臟耐受度**：{risk_txt}\n"
        f"- **出手頻率與勝率**：這段期間共交易 **{trades} 次**、勝率 **{win_rate:.1f}%**（已扣除真實券商手續費與證交稅）。"
    )


def _render_beginner_glossary() -> None:
    """呈現新手專用可折疊白話小抄。"""
    with st.expander("📖 新手白話小抄：30 秒看懂所有名詞與 3 步驟上手", expanded=False):
        g1, g2 = st.columns(2)
        with g1:
            st.markdown(
                """
**🧭 新手最簡單 3 步驟用法：**
1. **先挑股（分頁 1 或 3）**：按下掃描，優先看 **綜合分數高（🟢 強力關注）** 或 **現在幾樓（60 日位階 25% 以下）** 的標的。
2. **再模擬考（分頁 2）**：把代號填進回測，看看過去 3 年這套規則會不會賺、**最慘套牢幾 %** 你能不能接受。
3. **小量驗證**：把訊號當成紀律參考，**不要盲目單壓**！

**📊 選股名詞白話翻譯：**
- **台版 KD（0～100）**：股價冷熱溫度計。`20 以下` 跌太深易反彈、`80 以上` 太熱別亂追；K 往上穿 D＝短線轉強。
- **60 日位階 %**：過去 3 個月股價現在在幾樓？`0%` 是地板便宜價、`100%` 是天花板貴價。
- **ETF 折溢價 %**：正太多（> `+1.5%`）代表「市場買貴了（溢價）」，負的代表打折買（折價）。
                """
            )
        with g2:
            st.markdown(
                """
**📈 回測績效白話翻譯：**
- **不作弊成交（T+1 開盤）**：今天收盤才看到的訊號，只能**明天開盤才能買**，完全照真實交易計算。
- **除權息還原**：把領過的股息算回股價裡，避免除息日被誤判成大跌。
- **年化報酬（CAGR）**：平均一年幫你賺幾 %，可直接跟定存（1.5%）或 0050（約 8～10%）比。
- **最大回撤（MDD）**：歷史上最慘時，帳面從最高點往下掉過幾 %（衡量心臟承受度）。
- **夏普比率（Sharpe）**：風險 CP 值；大於 `1.0` 不錯、大於 `1.5` 很優秀。
- **停損冷卻日**：剛停損出場先冷靜幾天，避免隔天立刻追買又被巴一次。
                """
            )


# =============================================================================
# 側邊欄：初學者 / 資深專業版切換 ＋ 全域設定
# =============================================================================
st.session_state.setdefault("quant_refresh_counter", 0)
st.session_state.setdefault("quant_user_level", "🌱 初學者白話版")

with st.sidebar:
    st.header("👤 使用者介面模式", anchor=False)
    user_level = st.segmented_control(
        "選擇介面深度",
        options=["🌱 初學者白話版", "🎓 資深專業版"],
        default=st.session_state["quant_user_level"],
        required=True,
        label_visibility="collapsed",
        key="quant_level_ctrl",
    )
    st.session_state["quant_user_level"] = user_level
    is_beginner = user_level == "🌱 初學者白話版"

    if is_beginner:
        st.info(
            "已啟用**白話精簡模式**：隱藏繁雜參數、只保留重點欄位並自動產生白話解讀。隨時可切回「資深專業版」。",
            title="🌱 初學者友善介面",
            icon=":material/school:",
        )
    else:
        st.success(
            "已啟用**資深專業模式**：完整開放五大因子權重、交易成本細項、28 欄量化數據與全部 4 張 ECharts 專業圖表。",
            title="🎓 專業量化介面",
            icon=":material/monitoring:",
        )

    offline_demo = st.toggle(
        "離線演練模式（使用模擬資料）",
        value=False,
        help="沒網路或想先拿假資料練習操作時可以打開；關閉就會抓台股真實資料。",
    )
    st.divider()

    if is_beginner:
        st.caption("💰 交易成本已自動套用台股常見設定：電子單手續費 2.8 折（最低 20 元）、一般股稅 0.3%、ETF 稅 0.1%。")
        cost_cfg = CostConfig(commission_discount=0.28, min_commission=20.0, slippage_bps=5.0)
    else:
        st.subheader("💰 台股交易成本參數", anchor=False)
        commission_discount = st.slider(
            "券商手續費折讓（0.28 = 2.8 折）",
            min_value=0.10,
            max_value=1.00,
            value=0.28,
            step=0.01,
        )
        min_commission = st.number_input("單筆最低手續費（元）", min_value=1, max_value=50, value=20, step=1)
        slippage_bps = st.slider("單邊滑價估計（bps，5=0.05%）", min_value=0, max_value=30, value=5, step=1)
        cost_cfg = CostConfig(
            commission_discount=float(commission_discount),
            min_commission=float(min_commission),
            slippage_bps=float(slippage_bps),
        )
        st.caption(
            f"有效單邊手續費：{cost_cfg.effective_commission_rate()*100:.4f}%｜"
            f"一般股證交稅 0.3%｜ETF 證交稅 0.1%"
        )

    if st.button("重新抓取最新市場資料", icon=":material/refresh:", width="stretch"):
        st.session_state["quant_refresh_counter"] += 1
        st.cache_data.clear()
        st.toast("已清除快取，下次掃描或回測將重新抓取最新資料。")

    st.divider()
    st.caption(f"系統版本：v{APP_VERSION}｜免責聲明：本工具僅供量化研究與歷史模擬驗證，不構成投資建議。")


# =============================================================================
# 頁首標題、模式徽章與新手白話小抄
# =============================================================================
with st.container(horizontal=True, vertical_alignment="center"):
    st.title("台股個人量化投資戰情室", anchor=False)
    st.badge(
        "🌱 初學者白話版" if is_beginner else "🎓 資深專業版",
        icon=":material/school:" if is_beginner else ":material/verified:",
        color="green" if is_beginner else "primary",
    )
    st.badge(f"v{APP_VERSION}", icon=":material/monitoring:", color="gray")

if is_beginner:
    _render_beginner_glossary()

tab_labels = (
    [
        ":material/radar: 1. 盤後挑股打分數",
        ":material/show_chart: 2. 歷史模擬考（回測）",
        ":material/savings: 3. 存股與 ETF 便宜區",
        ":material/tune: 4. 自動找最佳參數",
    ]
    if is_beginner
    else [
        ":material/radar: 盤後多因子選股掃描",
        ":material/show_chart: 單檔策略回測與圖表",
        ":material/savings: 存股高息與 ETF 位階",
        ":material/tune: 參數網格最佳化",
    ]
)

tab_scan, tab_bt, tab_etf, tab_opt = st.tabs(
    tab_labels,
    key="quant_tabs",
    on_change="rerun",
)


# =============================================================================
# 分頁 1：盤後多因子選股掃描
# =============================================================================
def _sync_profile_weights() -> None:
    """切換多因子評分風格時，即時同步五組權重滑桿數值。"""
    chosen = st.session_state.get("scan_profile_sel", "全能多因子平衡")
    bw = SCAN_PROFILES.get(chosen, next(iter(SCAN_PROFILES.values())))
    st.session_state["w_tech"] = int(bw.technical)
    st.session_state["w_chip"] = int(bw.chips)
    st.session_state["w_vol"] = int(bw.volume)
    st.session_state["w_fund"] = int(bw.fundamental)
    st.session_state["w_rng"] = int(bw.etf_range)


if "w_tech" not in st.session_state:
    _init_w = SCAN_PROFILES["全能多因子平衡"]
    st.session_state["w_tech"] = int(_init_w.technical)
    st.session_state["w_chip"] = int(_init_w.chips)
    st.session_state["w_vol"] = int(_init_w.volume)
    st.session_state["w_fund"] = int(_init_w.fundamental)
    st.session_state["w_rng"] = int(_init_w.etf_range)

with tab_scan:
    if tab_scan.open:
        if is_beginner:
            st.caption("💡 挑選一組想看的股票清單，按下「開始掃描」，電腦會自動從趨勢、法人買賣、價位高低打出 0～100 分！")

        c1, c2, c3 = st.columns([1.6, 1.3, 1.1], vertical_alignment="bottom")
        preset_name = c1.selectbox("選擇要掃描的股票清單", options=list(WATCHLIST_PRESETS.keys()))
        profile_name = c2.selectbox(
            "選擇挑股風格",
            options=list(SCAN_PROFILES.keys()),
            key="scan_profile_sel",
            on_change=_sync_profile_weights,
        )
        scan_years = c3.selectbox("參考歷史長度", options=[1, 2, 3], format_func=lambda y: f"近 {y} 年")

        custom_syms_txt = st.text_input(
            "或輸入你想查的台股／ETF 代號（用逗號隔開，留空則掃描上方清單）",
            placeholder="例如：2330, 2454, 0050, 00878, 00685L, 2881",
        )

        inc_chips = True
        inc_fund = True
        if is_beginner:
            weights = SCAN_PROFILES[profile_name]
        else:
            with st.expander("進階自訂五大因子權重與掃描選項", expanded=False):
                wc = st.columns(5)
                w_tech = wc[0].slider("技術動能", 0, 100, key="w_tech")
                w_chip = wc[1].slider("法人籌碼", 0, 100, key="w_chip")
                w_vol = wc[2].slider("量能突破", 0, 100, key="w_vol")
                w_fund = wc[3].slider("基本面價值", 0, 100, key="w_fund")
                w_rng = wc[4].slider("ETF/區間位階", 0, 100, key="w_rng")
                opt_c1, opt_c2 = st.columns(2)
                inc_chips = opt_c1.checkbox("整合證交所近 5 日三大法人籌碼（T86）", value=True)
                inc_fund = opt_c2.checkbox("整合上市櫃本益比／淨值比／殖利率", value=True)
            weights = FactorWeights(w_tech, w_chip, w_vol, w_fund, w_rng)

        if st.button("執行盤後多因子選股掃描", type="primary", icon=":material/search:"):
            target_syms = (
                [clean_tw_code(s) for s in custom_syms_txt.split(",") if s.strip()]
                if custom_syms_txt.strip()
                else WATCHLIST_PRESETS[preset_name]
            )
            prog = st.progress(0.0, text="準備載入台股市場資料...")

            def _cb(idx: int, total: int, code: str) -> None:
                prog.progress(idx / max(1, total), text=f"已完成 ({idx}/{total})：{code} {FALLBACK_NAMES.get(code, '')}")

            mock_map = None
            if offline_demo:
                mock_map = {
                    s: _load_symbol_data(s, int(scan_years), True, 0)[0]
                    for s in target_syms
                }

            failed_codes: list[str] = []
            scan_df = scan_watchlist(
                symbols=target_syms,
                weights=weights,
                years=int(scan_years),
                include_chips=inc_chips,
                include_fundamentals=inc_fund,
                force_refresh=(st.session_state["quant_refresh_counter"] > 0),
                progress_cb=_cb,
                custom_price_map=mock_map,
                failed_out=failed_codes,
            )
            prog.empty()
            st.session_state["last_scan_df"] = scan_df
            st.session_state["last_scan_failed"] = failed_codes

        failed_list = st.session_state.get("last_scan_failed", [])
        if failed_list:
            st.warning(
                f"以下 {len(failed_list)} 檔標的因網路限流、代號有誤或交易日不足而略過：{', '.join(failed_list)}",
                title="部分標的略過提醒",
                icon=":material/warning:",
            )

        scan_df = st.session_state.get("last_scan_df")
        if isinstance(scan_df, pd.DataFrame) and not scan_df.empty:
            k1, k2, k3, k4 = st.columns(4)
            strong_cnt = int((scan_df["綜合分數"] >= 74).sum())
            bull_cnt = int(scan_df["觸發特徵"].str.contains("均線多頭", na=False).sum())
            low_rng_cnt = int((scan_df["60日位階%"] <= 25).sum())
            k1.metric("掃描完成標的", f"{len(scan_df)} 檔", border=True)
            k2.metric("🟢 強力關注（>=74分）", f"{strong_cnt} 檔", border=True)
            k3.metric("趨勢往上（均線多頭）", f"{bull_cnt} 檔", border=True)
            k4.metric("便宜低檔區（<=25%）", f"{low_rng_cnt} 檔", border=True)

            if is_beginner:
                top_row = scan_df.iloc[0]
                st.success(
                    f"這次掃描最高分為 **{top_row['代號']} {top_row['名稱']}**（{top_row['綜合分數']:.1f} 分，{top_row['訊號等級']}，亮點：{top_row['觸發特徵']}）。"
                    f"建議挑前 2～3 檔順眼的標的，切到第 2 個分頁做「歷史模擬考（回測）」再決定！",
                    title="🎯 白話快速解讀",
                    icon=":material/lightbulb:",
                )
                beginner_cols = [
                    "代號", "名稱", "收盤價", "日漲跌%", "綜合分數",
                    "訊號等級", "價位高低", "冷熱狀態", "殖利率%", "白話一句話建議",
                ]
                st.dataframe(
                    scan_df[beginner_cols],
                    hide_index=True,
                    width="stretch",
                    alt="初學者白話版台股盤後選股排行榜",
                    column_config={
                        "代號": st.column_config.TextColumn("代號", pinned=True),
                        "名稱": st.column_config.TextColumn("名稱", pinned=True),
                        "收盤價": st.column_config.NumberColumn("收盤價", format="%.2f"),
                        "日漲跌%": st.column_config.NumberColumn("今日漲跌", format="%+.2f%%"),
                        "綜合分數": st.column_config.ProgressColumn("總評分（越高越好）", min_value=0, max_value=100, format="%.1f"),
                        "價位高低": st.column_config.TextColumn("近3月貴不貴"),
                        "冷熱狀態": st.column_config.TextColumn("短線冷熱"),
                        "殖利率%": st.column_config.NumberColumn("殖利率", format="%.2f%%"),
                        "白話一句話建議": st.column_config.TextColumn("白話一句話建議"),
                    },
                )
            else:
                st.dataframe(
                    scan_df,
                    hide_index=True,
                    width="stretch",
                    alt="專業版台股盤後多因子選股掃描完整排行榜",
                    column_config={
                        "代號": st.column_config.TextColumn("代號", pinned=True),
                        "名稱": st.column_config.TextColumn("名稱", pinned=True),
                        "收盤價": st.column_config.NumberColumn("收盤價", format="%.2f"),
                        "日漲跌%": st.column_config.NumberColumn("日漲跌%", format="%+.2f%%"),
                        "綜合分數": st.column_config.ProgressColumn("綜合分數", min_value=0, max_value=100, format="%.1f"),
                        "台版K": st.column_config.NumberColumn("台版K", format="%.1f"),
                        "台版D": st.column_config.NumberColumn("台版D", format="%.1f"),
                        "量比": st.column_config.NumberColumn("量比", format="%.2fx"),
                        "60日位階%": st.column_config.ProgressColumn("60日位階", min_value=0, max_value=100, format="%.1f%%"),
                        "殖利率%": st.column_config.NumberColumn("殖利率%", format="%.2f%%"),
                        "ETF折溢價%": st.column_config.NumberColumn("ETF折溢價%", format="%+.2f%%"),
                    },
                )

            top10 = scan_df.head(10).iloc[::-1].copy()
            top10["標的"] = top10["代號"] + " " + top10["名稱"]
            st.echarts_chart(
                {
                    "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                    "grid": {"left": 140, "right": 30, "top": 20, "bottom": 30},
                    "dataset": {"source": top10[["標的", "綜合分數", "技術分", "籌碼分"]]},
                    "xAxis": {"type": "value", "min": 0, "max": 100},
                    "yAxis": {"type": "category"},
                    "series": [
                        {
                            "type": "bar",
                            "name": "綜合分數",
                            "encode": {"x": "綜合分數", "y": "標的"},
                            "label": {"show": True, "position": "right"},
                        }
                    ],
                },
                height=340,
                alt="盤後選股綜合分數前十名橫條比較圖",
            )

            dl1, dl2 = st.columns(2)
            dl1.download_button(
                "下載 CSV 選股報表（UTF-8）",
                data=scan_df.to_csv(index=False).encode("utf-8-sig"),
                file_name="tw_quant_scan.csv",
                mime="text/csv",
                icon=":material/download:",
                width="stretch",
            )
            dl2.download_button(
                "下載 Excel 選股報表（含白話總覽＋小抄 .xlsx）",
                data=dataframe_to_excel_bytes(scan_df, sheet_name="盤後選股掃描", include_plain_sheets=True),
                file_name="tw_quant_scan.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/table_view:",
                width="stretch",
            )
        else:
            st.info(
                "請點選上方「執行盤後多因子選股掃描」，系統就會自動幫清單裡的股票打分數並標出亮點！",
                title="準備開始掃描",
                icon=":material/info:",
            )


# =============================================================================
# 分頁 2：單檔策略歷史回測與 ECharts 視覺化
# =============================================================================
with tab_bt:
    if tab_bt.open:
        if is_beginner:
            st.caption("💡 輸入一檔你想研究的股票代號，讓電腦用過去的真實股價幫你做「模擬考」，看看這套規則會不會賺、最慘跌過幾 %。")

        r1c1, r1c2, r1c3, r1c4 = st.columns([1.1, 2.2, 0.9, 1.0], vertical_alignment="bottom")
        bt_symbol = clean_tw_code(r1c1.text_input("台股／ETF 代號", value="2330", key="bt_sym"))
        strat_label_map = BEGINNER_STRATEGY_LABELS if is_beginner else STRATEGY_CATALOG
        bt_strategy = r1c2.selectbox(
            "選擇買賣規則" if is_beginner else "量化交易策略",
            options=list(STRATEGY_CATALOG.keys()),
            format_func=lambda k: strat_label_map[k],
            key="bt_strat",
        )
        bt_years = r1c3.selectbox("回測年數", options=[1, 2, 3, 5], index=2, format_func=lambda y: f"{y} 年", key="bt_yr")
        bt_capital = r1c4.number_input("模擬本金（元）", min_value=100_000, max_value=50_000_000, value=1_000_000, step=100_000)

        if is_beginner:
            ma_s, ma_m, ma_l, lot_unit, vol_th = 5, 20, 60, 1000, 1.2
            kd_buy, cd_days = 35, 3
            with st.expander("調整停損與停利保護（新手可保持預設）", expanded=False):
                bf1, bf2, bf3 = st.columns(3)
                sl_pct = bf1.slider("賠幾 % 要認賠停損（0=不停損）", 0.0, 25.0, 8.0, 1.0, key="b_sl") / 100.0
                tp_pct = bf2.slider("賺幾 % 先落袋為安（0=不設上限）", 0.0, 60.0, 25.0, 1.0, key="b_tp") / 100.0
                tr_pct = bf3.slider("從高點回落幾 % 鎖住獲利", 0.0, 25.0, 10.0, 1.0, key="b_tr") / 100.0
        else:
            with st.expander("策略指標與停損停利參數設定", expanded=False):
                p1, p2, p3, p4, p5 = st.columns(5)
                ma_s = p1.number_input("短均線 (MA)", min_value=3, max_value=20, value=5)
                ma_m = p2.number_input("中均線 (MA)", min_value=10, max_value=60, value=20)
                ma_l = p3.number_input("長均線 (MA)", min_value=30, max_value=120, value=60)
                lot_unit = p4.selectbox("下單單位", options=[1000, 1], format_func=lambda x: "整張 (1000股)" if x == 1000 else "零股 (1股)")
                vol_th = p5.slider("量比門檻", 0.5, 2.5, 1.2, 0.1)

                f1, f2, f3, f4, f5 = st.columns(5)
                sl_pct = f1.slider("固定停損 %（0=停用）", 0.0, 25.0, 8.0, 1.0) / 100.0
                tp_pct = f2.slider("固定停利 %（0=停用）", 0.0, 60.0, 25.0, 1.0) / 100.0
                tr_pct = f3.slider("移動停利 %（0=停用）", 0.0, 25.0, 10.0, 1.0) / 100.0
                kd_buy = f4.slider("KD 低檔買進門檻", 15, 55, 35, 5)
                cd_days = f5.number_input("停損冷卻日", min_value=0, max_value=15, value=3, step=1)

        flt1, flt2 = st.columns(2)
        use_mkt_filter = flt1.checkbox(
            "🛡️ 啟用大盤多空濾網（台灣加權指數站上季線才買進）",
            value=False,
            key="bt_mkt_filter",
        )
        enforce_limits = flt2.checkbox(
            "🔒 台股 10% 漲跌停寫實撮合（鎖漲停買不到／鎖跌停延後賣）",
            value=True,
            key="bt_limits",
        )

        act1, act2 = st.columns(2)
        run_single_bt = act1.button("執行歷史策略回測", type="primary", icon=":material/play_arrow:", width="stretch")
        run_pk_bt = act2.button("一鍵 5 大策略橫向 PK 擂台", type="secondary", icon=":material/compare_arrows:", width="stretch")

        if run_single_bt or run_pk_bt:
            with st.spinner(f"正在載入 {bt_symbol} 還原日線並執行 T+1 真實模擬回測..."):
                ohlcv, mkt = _load_symbol_data(bt_symbol, int(bt_years), offline_demo, st.session_state["quant_refresh_counter"])
                taiex_df = _load_taiex_data(int(bt_years), offline_demo, st.session_state["quant_refresh_counter"]) if use_mkt_filter else None
                if ohlcv.empty:
                    st.error(f"無法取得 {bt_symbol} 的歷史資料，請確認代號或開啟離線演練模式。", title="資料載入失敗")
                else:
                    ind = compute_indicators(ohlcv, IndicatorParams(ma_short=int(ma_s), ma_mid=int(ma_m), ma_long=int(ma_l)))
                    bt_cfg = BacktestConfig(
                        initial_capital=float(bt_capital),
                        lot_size=int(lot_unit),
                        stop_loss_pct=sl_pct,
                        take_profit_pct=tp_pct,
                        trailing_stop_pct=tr_pct,
                        cooldown_days=int(cd_days),
                        enforce_price_limits=bool(enforce_limits),
                        use_market_filter=bool(use_mkt_filter),
                        cost=cost_cfg,
                    )
                    if run_single_bt:
                        sig = generate_strategy_signals(ind, strategy_id=bt_strategy, kd_buy_th=float(kd_buy), vol_ratio_th=float(vol_th))
                        res = run_backtest(ind, sig, symbol=bt_symbol, strategy_id=bt_strategy, cfg=bt_cfg, market_df=taiex_df)
                        st.session_state["last_bt_bundle"] = (res, ind, mkt)
                    if run_pk_bt:
                        pk_df = compare_all_strategies(
                            ind, symbol=bt_symbol, cfg=bt_cfg, market_df=taiex_df,
                            kd_buy_th=float(kd_buy), vol_ratio_th=float(vol_th),
                        )
                        st.session_state["last_pk_bundle"] = (pk_df, bt_symbol, mkt)

        pk_bundle = st.session_state.get("last_pk_bundle")
        if pk_bundle is not None:
            pk_df, pk_sym, pk_mkt = pk_bundle
            if isinstance(pk_df, pd.DataFrame) and not pk_df.empty:
                st.subheader(f"⚔️ 5 大策略橫向 PK 擂台：{pk_sym} {FALLBACK_NAMES.get(pk_sym, '')}（{pk_mkt}）", anchor=False)
                strat_only = pk_df[pk_df["策略代號"] != "buy_hold"]
                if not strat_only.empty:
                    champ = strat_only.iloc[0]
                    st.success(
                        f"這檔標的歷史 CP 值最高策略為：**{champ['策略名稱']}**（總報酬 **{champ['總報酬%']:+.2f}%**、年化 **{champ['年化CAGR%']:+.2f}%**、最大回撤 **{champ['最大回撤MDD%']:.2f}%**、交易 {int(champ['交易次數'])} 次）。",
                        title="🏆 本場 PK 冠軍策略",
                        icon=":material/emoji_events:",
                    )
                pk_cols = (
                    ["策略名稱", "總報酬%", "年化CAGR%", "最大回撤MDD%", "勝率%", "交易次數"]
                    if is_beginner
                    else ["策略名稱", "總報酬%", "年化CAGR%", "最大回撤MDD%", "夏普Sharpe", "勝率%", "交易次數", "獲利因子", "持有時間%"]
                )
                st.dataframe(
                    pk_df[pk_cols],
                    hide_index=True,
                    width="stretch",
                    alt="單檔標的五大策略與買進持有績效橫向比較表",
                    column_config={
                        "總報酬%": st.column_config.NumberColumn("總報酬%", format="%+.2f%%"),
                        "年化CAGR%": st.column_config.NumberColumn("平均年報酬%" if is_beginner else "年化CAGR%", format="%+.2f%%"),
                        "最大回撤MDD%": st.column_config.NumberColumn("最慘套牢%" if is_beginner else "最大回撤MDD%", format="%.2f%%"),
                        "勝率%": st.column_config.NumberColumn("勝率%", format="%.1f%%"),
                    },
                )
                pk_chart_df = pk_df[["策略名稱", "總報酬%"]].copy()
                pk_chart_df["簡稱"] = pk_chart_df["策略名稱"].str.slice(0, 14)
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
                        "grid": {"left": 150, "right": 35, "top": 18, "bottom": 25},
                        "dataset": {"source": pk_chart_df.iloc[::-1][["簡稱", "總報酬%"]]},
                        "xAxis": {"type": "value"},
                        "yAxis": {"type": "category"},
                        "series": [
                            {
                                "type": "bar",
                                "name": "總報酬%",
                                "encode": {"x": "總報酬%", "y": "簡稱"},
                                "label": {"show": True, "position": "right", "formatter": "{@[1]}%"},
                            }
                        ],
                    },
                    height=260,
                    alt="五大策略與買進持有總報酬率橫條比較圖",
                )
                st.divider()

        bundle = st.session_state.get("last_bt_bundle")
        if bundle is not None:
            res, ind, mkt = bundle
            m = res.metrics
            if "error" in m:
                st.error(m["error"], title="回測無法完成")
            else:
                extra_notes = []
                if m.get("market_filter_active"):
                    extra_notes.append("🛡️ 已啟用大盤季線濾網")
                if m.get("blocked_limit_up", 0) > 0:
                    extra_notes.append(f"鎖漲停買不到 {m['blocked_limit_up']} 次")
                if m.get("delayed_limit_down", 0) > 0:
                    extra_notes.append(f"鎖跌停延後賣 {m['delayed_limit_down']} 次")
                note_suffix = ("｜" + "・".join(extra_notes)) if extra_notes else ""
                st.caption(
                    f"標的：**{m['symbol']} {FALLBACK_NAMES.get(m['symbol'], '')}**（{mkt}）｜"
                    f"模擬期間：{m['start_date']} ～ {m['end_date']}｜"
                    f"證交稅率：{m['tax_rate_pct']:.2f}%｜已扣手續費與稅：{m['total_fees_taxes']:,.0f} 元{note_suffix}"
                )
                if m.get("used_odd_lot_fallback"):
                    st.info("因標的股價高於單張預算，系統已自動改以零股計算（避免因買不起整張而出現 0 交易）。", title="高價股零股自動降級", icon=":material/info:")
                if m.get("holding_at_end"):
                    st.info(
                        f"模擬期末仍持有部位（未實現損益：**{m['unrealized_pnl']:+,.0f} 元 / {m['unrealized_pct']:+.2f}%**，已計入期末總資金）。",
                        title="期末持有中部位",
                        icon=":material/inventory_2:",
                    )

                if is_beginner:
                    st.success(_build_beginner_backtest_summary(m), title="📝 30 秒白話體檢結論", icon=":material/fact_check:")
                    b1, b2, b3, b4 = st.columns(4)
                    b1.metric("總報酬率", f"{m['total_return_pct']:+.2f}%", delta=f"對比買著不動 {m['total_return_pct'] - m['bh_return_pct']:+.2f}%", border=True)
                    b2.metric("平均每年賺（年化）", f"{m['cagr_pct']:+.2f}%", border=True)
                    b3.metric("最慘套牢幅度（MDD）", f"{m['mdd_pct']:.2f}%", border=True)
                    b4.metric("勝率 / 交易次數", f"{m['win_rate_pct']:.1f}% ({m['trade_count']}次)", border=True)
                else:
                    m1, m2, m3, m4, m5, m6 = st.columns(6)
                    m1.metric("總報酬率", f"{m['total_return_pct']:+.2f}%", delta=f"vs 買進持有 {m['total_return_pct'] - m['bh_return_pct']:+.2f}%", border=True)
                    m2.metric("年化報酬 CAGR", f"{m['cagr_pct']:+.2f}%", border=True)
                    m3.metric("最大回撤 MDD", f"{m['mdd_pct']:.2f}%", border=True)
                    m4.metric("夏普比率", f"{m['sharpe']:.2f}", border=True)
                    m5.metric("勝率 / 交易數", f"{m['win_rate_pct']:.1f}% ({m['trade_count']}筆)", border=True)
                    m6.metric("獲利因子", f"{m['profit_factor']:.2f}", border=True)

                st.subheader("資金成長曲線（照策略買賣 vs 買著不動）" if is_beginner else "資金淨值曲線與最大回撤（MDD）", anchor=False)
                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"top": 0},
                        "dataZoom": [{"type": "inside"}, {"type": "slider", "height": 20}],
                        "dataset": {"source": res.equity_df[["Date", "Equity", "Benchmark"]]},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "scale": True},
                        "series": [
                            {"type": "line", "name": "照策略買賣的總資金" if is_beginner else "量化策略淨值", "showSymbol": False, "lineStyle": {"width": 2.5}, "encode": {"x": "Date", "y": "Equity"}},
                            {"type": "line", "name": "傻傻買著不動" if is_beginner else "買進持有基準", "showSymbol": False, "lineStyle": {"width": 1.6, "type": "dashed"}, "encode": {"x": "Date", "y": "Benchmark"}},
                        ],
                    },
                    height=330,
                    alt="量化策略資金淨值曲線與同期買進持有基準對照圖",
                )

                if not is_beginner:
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis"},
                            "dataset": {"source": res.equity_df[["Date", "Drawdown"]]},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value", "max": 0},
                            "series": [
                                {
                                    "type": "line",
                                    "name": "回撤 Drawdown%",
                                    "showSymbol": False,
                                    "areaStyle": {"opacity": 0.28},
                                    "itemStyle": {"color": "#ef4444"},
                                    "encode": {"x": "Date", "y": "Drawdown"},
                                }
                            ],
                        },
                        height=200,
                        alt="策略歷史回撤百分比走勢圖",
                    )

                chart_df = ind.reset_index().copy()
                chart_df["DateStr"] = chart_df["Date"].dt.strftime("%Y-%m-%d")
                for col in ["Close", "MA_S", "MA_M", "MA_L", "BB_Upper", "BB_Lower", "K", "D"]:
                    chart_df[col] = chart_df[col].round(2)

                st.subheader("股價、均線與買賣點標記（🟢買進 / 🔴賣出）" if is_beginner else "還原股價、均線、布林通道與買賣訊號標記", anchor=False)
                mark_points: list[dict] = []
                if not res.trades_df.empty:
                    for tr in res.trades_df.itertuples(index=False):
                        mark_points.append(
                            {
                                "name": "買進",
                                "coord": [str(tr.進場日), float(tr.買進價)],
                                "value": "買",
                                "symbolSize": 34,
                                "itemStyle": {"color": "#16a34a"},
                            }
                        )
                        mark_points.append(
                            {
                                "name": str(tr.出場原因),
                                "coord": [str(tr.出場日), float(tr.賣出價)],
                                "value": "賣",
                                "symbolSize": 34,
                                "itemStyle": {"color": "#dc2626"},
                            }
                        )

                close_series: dict = {
                    "type": "line",
                    "name": "還原收盤價",
                    "showSymbol": False,
                    "lineStyle": {"width": 2.2},
                    "encode": {"x": "DateStr", "y": "Close"},
                }
                if mark_points:
                    close_series["markPoint"] = {"data": mark_points, "label": {"color": "#ffffff", "fontSize": 11}}

                price_series = [
                    close_series,
                    {"type": "line", "name": "週線 (短均)" if is_beginner else "短均線", "showSymbol": False, "lineStyle": {"width": 1.3}, "encode": {"x": "DateStr", "y": "MA_S"}},
                    {"type": "line", "name": "月線 (中均)" if is_beginner else "中均線", "showSymbol": False, "lineStyle": {"width": 1.5}, "encode": {"x": "DateStr", "y": "MA_M"}},
                    {"type": "line", "name": "季線 (長均)" if is_beginner else "長均線", "showSymbol": False, "lineStyle": {"width": 1.5}, "encode": {"x": "DateStr", "y": "MA_L"}},
                ]
                if not is_beginner:
                    price_series.extend(
                        [
                            {"type": "line", "name": "布林上軌", "showSymbol": False, "lineStyle": {"width": 1, "type": "dotted"}, "encode": {"x": "DateStr", "y": "BB_Upper"}},
                            {"type": "line", "name": "布林下軌", "showSymbol": False, "lineStyle": {"width": 1, "type": "dotted"}, "encode": {"x": "DateStr", "y": "BB_Lower"}},
                        ]
                    )

                st.echarts_chart(
                    {
                        "tooltip": {"trigger": "axis"},
                        "legend": {"top": 0},
                        "dataZoom": [{"type": "inside", "start": 0}, {"type": "slider", "height": 20, "start": 0}],
                        "dataset": {"source": chart_df[["DateStr", "Close", "MA_S", "MA_M", "MA_L", "BB_Upper", "BB_Lower"]]},
                        "xAxis": {"type": "category"},
                        "yAxis": {"type": "value", "scale": True},
                        "series": price_series,
                    },
                    height=350,
                    alt="標的還原收盤價、均線與買進賣出箭頭標記技術走勢圖",
                )

                if not is_beginner:
                    st.echarts_chart(
                        {
                            "tooltip": {"trigger": "axis"},
                            "legend": {"top": 0},
                            "dataset": {"source": chart_df[["DateStr", "K", "D"]]},
                            "xAxis": {"type": "category"},
                            "yAxis": {"type": "value", "min": 0, "max": 100},
                            "series": [
                                {
                                    "type": "line",
                                    "name": "台版 K(9)",
                                    "showSymbol": False,
                                    "encode": {"x": "DateStr", "y": "K"},
                                    "markLine": {"silent": True, "symbol": "none", "data": [{"yAxis": 80}, {"yAxis": 20}]},
                                },
                                {"type": "line", "name": "台版 D(9)", "showSymbol": False, "encode": {"x": "DateStr", "y": "D"}},
                            ],
                        },
                        height=220,
                        alt="台版遞迴平滑 KD 指標副圖，含 20 與 80 超買超賣線",
                    )

                st.subheader("歷史每一筆買賣明細", anchor=False)
                if res.trades_df.empty:
                    st.warning("此期間與參數下未觸發完整買賣交易，可改選其他策略再試。", title="尚無已平倉紀錄")
                else:
                    st.dataframe(
                        res.trades_df,
                        hide_index=True,
                        width="stretch",
                        alt="策略回測逐筆進出場交易明細表",
                        column_config={
                            "買進價": st.column_config.NumberColumn("買進價", format="%.2f"),
                            "賣出價": st.column_config.NumberColumn("賣出價", format="%.2f"),
                            "手續費與稅": st.column_config.NumberColumn("手續費與稅", format="%,.0f"),
                            "淨損益": st.column_config.NumberColumn("淨損益", format="%+,.0f"),
                            "報酬率%": st.column_config.NumberColumn("報酬率%", format="%+.2f%%"),
                        },
                    )
                    st.download_button(
                        "下載交易明細 Excel（.xlsx）",
                        data=dataframe_to_excel_bytes(res.trades_df, sheet_name="回測交易明細"),
                        file_name=f"bt_trades_{m['symbol']}_{m['strategy_id']}.xlsx",
                        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                        icon=":material/download:",
                    )


# =============================================================================
# 分頁 3：存股高息與 ETF 位階雷達
# =============================================================================
with tab_etf:
    if tab_etf.open:
        if is_beginner:
            st.markdown("專為**存股領息族**與**買 ETF（0050／高股息／正 2）**設計：一眼看出現在是不是便宜低檔區（25% 以下），以及 ETF 有沒有買貴（溢價 > 1.5%）。")
        else:
            st.markdown("專為**核心／高股息 ETF 存股族**與**槓桿正 2 ETF 區間交易者**打造，一次檢視 60 日位階、20 日乖離、殖利率與即時折溢價警戒。")

        etf_pool_choice = st.segmented_control(
            "選擇觀察主題",
            options=["核心與高股息 ETF 存股池", "槓桿正 2 與高波動 ETF 區間池", "金融與傳產防禦存股池"],
            default="核心與高股息 ETF 存股池",
            required=True,
        )
        if st.button("更新存股與 ETF 位階雷達", type="primary", icon=":material/track_changes:"):
            syms = WATCHLIST_PRESETS[etf_pool_choice]
            mock_map = {s: _load_symbol_data(s, 1, True, 0)[0] for s in syms} if offline_demo else None
            w_etf = SCAN_PROFILES["短線／ETF 區間低買"] if "正 2" in etf_pool_choice else SCAN_PROFILES["長線存股＋高殖利率"]
            with st.spinner("正在計算區間位階、殖利率與 ETF 折溢價..."):
                st.session_state["last_etf_df"] = scan_watchlist(
                    symbols=syms,
                    weights=w_etf,
                    years=1,
                    include_chips=True,
                    include_fundamentals=True,
                    force_refresh=(st.session_state["quant_refresh_counter"] > 0),
                    custom_price_map=mock_map,
                )

        etf_df = st.session_state.get("last_etf_df")
        if isinstance(etf_df, pd.DataFrame) and not etf_df.empty:
            show_cols = (
                ["代號", "名稱", "收盤價", "日漲跌%", "價位高低", "殖利率%", "ETF折溢價%", "訊號等級", "白話一句話建議"]
                if is_beginner
                else [
                    "代號", "名稱", "收盤價", "日漲跌%", "60日位階%", "20日乖離%",
                    "台版K", "殖利率%", "本益比PE", "ETF折溢價%", "法人5日(張)", "訊號等級", "觸發特徵",
                ]
            )
            st.dataframe(
                etf_df[show_cols],
                hide_index=True,
                width="stretch",
                alt="存股與 ETF 位階、殖利率與折溢價雷達表",
                column_config={
                    "代號": st.column_config.TextColumn("代號", pinned=True),
                    "名稱": st.column_config.TextColumn("名稱", pinned=True),
                    "收盤價": st.column_config.NumberColumn("收盤價", format="%.2f"),
                    "日漲跌%": st.column_config.NumberColumn("日漲跌%", format="%+.2f%%"),
                    "60日位階%": st.column_config.ProgressColumn("近3月價位（低=便宜）" if is_beginner else "60日位階（低=便宜）", min_value=0, max_value=100, format="%.1f%%"),
                    "20日乖離%": st.column_config.NumberColumn("20日乖離%", format="%+.2f%%"),
                    "殖利率%": st.column_config.NumberColumn("殖利率%", format="%.2f%%"),
                    "ETF折溢價%": st.column_config.NumberColumn("ETF折溢價%（>1.5%偏貴）" if is_beginner else "ETF折溢價%", format="%+.2f%%"),
                },
            )
            st.download_button(
                "匯出雷達報表（.xlsx）",
                data=dataframe_to_excel_bytes(etf_df[show_cols], sheet_name="ETF與存股雷達"),
                file_name="tw_etf_radar.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                icon=":material/download:",
            )
        else:
            st.info("點擊上方按鈕即可掃描最新便宜位階、殖利率與 ETF 折溢價。", title="ETF 與存股雷達", icon=":material/savings:")


# =============================================================================
# 分頁 4：策略參數最佳化與 70/30 樣本外盲測驗收
# =============================================================================
with tab_opt:
    if tab_opt.open:
        if is_beginner:
            st.info(
                "預設採用**「前 70% 找最佳參數 → 後 30% 沒看過的資料盲測」**：就像先拿舊考卷練習、再拿新考卷考試，"
                "如果新考卷也能顯示 **✅ 樣本外通過**，這組參數才真的夠穩健！",
                title="🌱 初學者看懂 70/30 盲測防作弊",
                icon=":material/school:",
            )
        else:
            st.warning(
                "建議優先使用 **70/30 樣本外盲測（Walk-Forward）** 檢驗參數穩健性；若訓練期高報酬但盲測期轉虧，代表該組參數存在過度擬合（Overfitting）。",
                title="量化樣本外防過擬合驗證",
                icon=":material/warning:",
            )

        opt_mode = st.segmented_control(
            "驗證模式",
            options=["🧪 70/30 樣本外盲測（推薦）", "📊 全期間 36 組網格掃描"],
            default="🧪 70/30 樣本外盲測（推薦）",
            required=True,
            key="opt_mode_ctrl",
        )

        oc1, oc2, oc3 = st.columns([1.2, 2.2, 1.0], vertical_alignment="bottom")
        opt_sym = clean_tw_code(oc1.text_input("測試標的代號", value="0050", key="opt_sym"))
        opt_label_map = BEGINNER_STRATEGY_LABELS if is_beginner else STRATEGY_CATALOG
        opt_strat = oc2.selectbox(
            "測試策略",
            options=list(STRATEGY_CATALOG.keys()),
            format_func=lambda k: opt_label_map[k],
            key="opt_strat",
        )
        opt_years = oc3.selectbox("歷史年數", options=[2, 3, 5], index=1, format_func=lambda y: f"{y} 年", key="opt_yr")
        opt_mkt_filter = st.checkbox("同時套用 🛡️ 大盤季線多空濾網", value=False, key="opt_mkt_flt")

        if st.button("執行參數掃描與盲測驗收", type="primary", icon=":material/tune:"):
            with st.spinner(f"正在對 {opt_sym} 執行參數掃描與驗證..."):
                ohlcv, _ = _load_symbol_data(opt_sym, int(opt_years), offline_demo, st.session_state["quant_refresh_counter"])
                taiex_df = _load_taiex_data(int(opt_years), offline_demo, st.session_state["quant_refresh_counter"]) if opt_mkt_filter else None
                if ohlcv.empty:
                    st.error(f"無法載入 {opt_sym} 歷史資料。", title="資料載入失敗")
                else:
                    base_bt = BacktestConfig(cost=cost_cfg, use_market_filter=bool(opt_mkt_filter))
                    if opt_mode.startswith("🧪"):
                        wf_df, wf_meta = walk_forward_optimize(
                            ohlcv=ohlcv,
                            symbol=opt_sym,
                            strategy_id=opt_strat,
                            base_cfg=base_bt,
                            train_ratio=0.70,
                            market_df=taiex_df,
                        )
                        st.session_state["last_opt_payload"] = ("wf", wf_df, wf_meta)
                    else:
                        res_grid = grid_search_optimize(
                            ohlcv=ohlcv,
                            symbol=opt_sym,
                            strategy_id=opt_strat,
                            base_cfg=base_bt,
                            market_df=taiex_df,
                        )
                        st.session_state["last_opt_payload"] = ("grid", res_grid, {})

        opt_payload = st.session_state.get("last_opt_payload")
        if opt_payload is not None:
            mode_tag, opt_df, opt_meta = opt_payload
            if "error" in opt_meta:
                st.error(opt_meta["error"], title="驗證無法完成")
            elif isinstance(opt_df, pd.DataFrame) and not opt_df.empty:
                if mode_tag == "wf":
                    st.caption(
                        f"📚 **前 70% 訓練期**：{opt_meta.get('train_range', '')} ｜ "
                        f"🧪 **後 30% 樣本外盲測期**：{opt_meta.get('test_range', '')}"
                    )
                    st.dataframe(
                        opt_df,
                        hide_index=True,
                        width="stretch",
                        alt="前70%訓練期與後30%樣本外盲測參數驗證排行榜",
                        column_config={
                            "訓練期年化%": st.column_config.NumberColumn("訓練期年化%", format="%+.2f%%"),
                            "盲測期總報酬%": st.column_config.NumberColumn("盲測期總報酬%", format="%+.2f%%"),
                            "盲測期MDD%": st.column_config.NumberColumn("盲測期MDD%", format="%.2f%%"),
                        },
                    )
                else:
                    show_opt = opt_df[["短均線", "中均線", "停損%", "停利%", "總報酬%", "年化CAGR%", "最大回撤MDD%", "勝率%", "交易次數"]] if is_beginner else opt_df
                    st.dataframe(
                        show_opt,
                        hide_index=True,
                        width="stretch",
                        alt="策略參數網格最佳化績效排行榜",
                        column_config={
                            "總報酬%": st.column_config.NumberColumn("總報酬%", format="%+.2f%%"),
                            "年化CAGR%": st.column_config.NumberColumn("平均年報酬%" if is_beginner else "年化CAGR%", format="%+.2f%%"),
                            "最大回撤MDD%": st.column_config.NumberColumn("最慘套牢%" if is_beginner else "最大回撤MDD%", format="%.2f%%"),
                            "勝率%": st.column_config.NumberColumn("勝率%", format="%.1f%%"),
                        },
                    )
