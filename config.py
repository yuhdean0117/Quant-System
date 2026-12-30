"""台股個人量化投資系統 — 全域設定與常數定義。

包含：
- 台股真實交易成本參數（手續費 0.1425% × 券商折讓、一般股 0.3% 與 ETF 0.1% 證交稅）
- 內建多組預設觀察標的池（權值龍頭、熱門高息與市值型 ETF、槓桿正 2 ETF、AI 供應鏈等）
- 本機快取與報表輸出路徑設定
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

TZ_TW = ZoneInfo("Asia/Taipei")

PROJECT_ROOT = Path(__file__).resolve().parent
CACHE_DIR = PROJECT_ROOT / "cache"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# =============================================================================
# 台股真實交易成本常數
# =============================================================================
BASE_COMMISSION_RATE = 0.001425  # 券商牌告手續費 0.1425%
STOCK_TAX_RATE = 0.003           # 一般上市櫃股票賣出證交稅 0.3%
ETF_TAX_RATE = 0.001             # 股票型／槓桿型 ETF 賣出證交稅 0.1%


@dataclass(frozen=True)
class CostConfig:
    """台股真實交易成本設定（無未來函數撮合用）。"""

    commission_discount: float = 0.28   # 券商電子下單折讓（預設 2.8 折）
    min_commission: float = 20.0        # 單筆最低手續費（台幣；若零股或券商優惠可設 1）
    slippage_bps: float = 5.0           # 預估滑價（基點 bps，5 bps = 0.05%）
    stock_tax_rate: float = STOCK_TAX_RATE
    etf_tax_rate: float = ETF_TAX_RATE

    def effective_commission_rate(self) -> float:
        return BASE_COMMISSION_RATE * self.commission_discount

    def tax_rate_for(self, symbol: str) -> float:
        return self.etf_tax_rate if is_etf_symbol(symbol) else self.stock_tax_rate


def is_etf_symbol(symbol: str) -> bool:
    """判斷台股代號是否為 ETF（台股 ETF 代號皆以 '00' 開頭）。"""
    code = clean_tw_code(symbol)
    return code.startswith("00")


def clean_tw_code(symbol: str) -> str:
    """將輸入代號統一整理為純台股代號（例如 '2330.TW' -> '2330'）。"""
    raw = str(symbol).strip().upper()
    for suffix in (".TWO", ".TW"):
        if raw.endswith(suffix):
            raw = raw[: -len(suffix)]
    return raw


# =============================================================================
# 內建台股代表性觀察清單（可直接掃描或自由增減）
# =============================================================================
WATCHLIST_PRESETS: dict[str, list[str]] = {
    "核心權值＋人氣 ETF（精選 20 檔）": [
        "2330", "2317", "2454", "2308", "2382",
        "2881", "2882", "2891", "2412", "1216",
        "0050", "0056", "00878", "00919", "00713",
        "00631L", "00675L", "00685L", "00688L", "00929",
    ],
    "核心與高股息 ETF 存股池": [
        "0050", "006208", "0056", "00878", "00919",
        "00713", "00915", "00929", "00850", "00692",
        "00757", "00830", "00922", "00923", "00733",
    ],
    "槓桿正 2 與高波動 ETF 區間池": [
        "00631L", "00663L", "00675L", "00685L", "00688L",
        "00670L", "00647L", "00637L", "00665L", "00680L",
    ],
    "半導體與 AI 供應鏈波段池": [
        "2330", "2454", "2303", "3711", "3034",
        "2317", "2382", "3231", "6669", "2308",
        "3017", "2345", "2376", "3661", "3529",
    ],
    "金融與傳產防禦存股池": [
        "2881", "2882", "2891", "2886", "2884",
        "2885", "2892", "5880", "2412", "3045",
        "4904", "1216", "2912", "9910", "1101",
    ],
}

# 常見台股中文名稱對照（離線或 OpenAPI 暫不可用時的友善備援）
FALLBACK_NAMES: dict[str, str] = {
    "2330": "台積電", "2317": "鴻海", "2454": "聯發科", "2308": "台達電",
    "2382": "廣達", "2303": "聯電", "3711": "日月光投控", "3034": "聯詠",
    "3231": "緯創", "6669": "緯穎", "3017": "奇鋐", "2345": "智邦",
    "2376": "技嘉", "3661": "世芯-KY", "3529": "力旺",
    "2881": "富邦金", "2882": "國泰金", "2891": "中信金", "2886": "兆豐金",
    "2884": "玉山金", "2885": "元大金", "2892": "第一金", "5880": "合庫金",
    "2412": "中華電", "3045": "台灣大", "4904": "遠傳", "1216": "統一",
    "2912": "統一超", "9910": "豐泰", "1101": "台泥",
    "0050": "元大台灣50", "006208": "富邦台50", "0056": "元大高股息",
    "00878": "國泰永續高股息", "00919": "群益台灣精選高息", "00713": "元大台灣高息低波",
    "00915": "凱基優選高股息30", "00929": "復華台灣科技優息", "00850": "元大臺灣ESG永續",
    "00692": "富邦公司治理", "00757": "統一FANG+", "00830": "國泰費城半導體",
    "00922": "國泰台灣領袖50", "00923": "群益台ESG低碳50", "00733": "富邦臺灣中小",
    "00631L": "元大台灣50正2", "00663L": "國泰臺灣加權正2", "00675L": "富邦臺灣加權正2",
    "00685L": "群益臺灣加權正2", "00688L": "國泰20年美債正2", "00670L": "富邦NASDAQ正2",
    "00647L": "元大S&P500正2", "00637L": "元大滬深300正2", "00665L": "富邦恒生國企正2",
    "00680L": "元大美債20正2",
}


def get_system_version() -> str:
    """以專案核心 Python 檔最新修改日期作為版本標記（YYYY.MM.DD）。"""
    mtimes = [p.stat().st_mtime for p in PROJECT_ROOT.glob("*.py") if p.is_file()]
    if not mtimes:
        return datetime.now(TZ_TW).strftime("%Y.%m.%d")
    return datetime.fromtimestamp(max(mtimes), tz=TZ_TW).strftime("%Y.%m.%d")
