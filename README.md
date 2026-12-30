# 📈 台股個人量化投資系統（TWSE / TPEx / ETF）

一套模組化、嚴格防範未來函數（No Look-ahead Bias）、完整計入台股真實手續費折讓與差異化證交稅的個人量化投資系統，兼具**終端機盤後自動排程（CSV/Excel）**與 **Streamlit 1.69 互動戰情室**雙模式，並內建**「🌱 初學者白話版 ／ 🎓 資深專業版」**一鍵介面切換與新手白話小抄。

## 系統架構圖

```mermaid
flowchart LR
    A["TWSE / TPEx OpenAPI<br/>(PE/PB/殖利率・T86法人・ETF折溢價)"] --> C["data_loader.py<br/>除權息還原・缺值填補・日快取"]
    B["yfinance<br/>(auto_adjust=True 還原價量)"] --> C
    C --> D["strategy_engine.py<br/>MA・布林・台版遞迴KD・RSI・5大因子評分"]
    D --> E["backtester.py<br/>T+1開盤撮合・手續費折讓・0.3%/0.1%稅"]
    D --> F["scanner.py<br/>多策略盤後掃描・CSV/Excel匯出"]
    E --> G["dashboard.py<br/>Streamlit 1.69 戰情室 (ECharts)"]
    F --> G
    E --> H["cli_runner.py<br/>終端機排程產報表"]
    F --> H
```

## 核心量化嚴謹性
1. **除權息與分割還原**：透過 `yfinance` 的 `auto_adjust=True` 自動還原配息與分割，並針對停牌缺值執行前向填補（`ffill`）與非正價格防呆。
2. **精準台版遞迴平滑 KD（9, 3, 3）**：採 $K_t = \frac{2}{3} K_{t-1} + \frac{1}{3} RSV_t$、$D_t = \frac{2}{3} D_{t-1} + \frac{1}{3} K_t$（初值 50），與三竹／XQ 看盤軟體一致。
3. **零未來函數（T+1 開盤撮合）**：T 日收盤訊號一律於 T+1 日開盤價加滑價執行；盤中停損若遇跳空跌破，強制以較不利之開盤價成交。
4. **台股真實成本**：買賣手續費 `0.1425% × 折讓`（含最低手續費），賣出證交稅自動區分**一般股 0.3%** 與 **ETF（00 開頭）0.1%**。

## 快速安裝與啟動
```bash
pip install -r requirements.txt
```
- **網頁戰情室**：雙擊 `啟動台股量化戰情室.bat`，或執行 `streamlit run app.py`（亦可執行 `streamlit run dashboard.py`）
- **部署 Streamlit Cloud**：上傳全部 `.py` 與 `requirements.txt`，Main file path 填 `app.py` 或 `dashboard.py` 皆可！
- **終端機盤後掃描**：雙擊 `執行盤後選股掃描.bat` 或執行：
  ```bash
  python cli_runner.py --mode scan --profile "全能多因子平衡"
  python cli_runner.py --mode backtest --symbol 2330 --strategy ma_trend --years 3
  ```
- **離線單元測試**：`python test_quant.py`
