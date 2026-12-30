"""Streamlit Community Cloud 預設入口檔（app.py）。

使用 `runpy.run_path` 轉執行 `dashboard.py`，確保每次互動觸發 Streamlit rerun 時皆完整重新執行，
同時保留 `dashboard.py` 與本機批次檔相容性。
"""

from __future__ import annotations

from pathlib import Path
import runpy

runpy.run_path(str(Path(__file__).resolve().with_name("dashboard.py")), run_name="__main__")
