"""report/REPORT.md -> report/REPORT.pdf (A4, headless Chrome/Edge), prints the page count (limit: 10).

    python report/make_pdf.py
"""
from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import markdown
from pypdf import PdfReader

HERE = Path(__file__).resolve().parent
BROWSERS = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe", "chromium", "google-chrome"]
CSS = """@page{size:A4;margin:14mm 13mm} body{font:10pt/1.35 'Segoe UI',Arial,sans-serif;color:#111}
h1{font-size:17pt;margin:0 0 4px} h2{font-size:12.5pt;margin:14px 0 4px;border-bottom:1px solid #ccc}
h3{font-size:11pt;margin:10px 0 3px} table{border-collapse:collapse;margin:5px 0;font-size:8.8pt}
td,th{border:1px solid #bbb;padding:2px 5px} th{background:#eef3f7} img{max-width:100%;display:block;margin:6px auto}
blockquote{color:#555;margin:4px 0;padding-left:8px;border-left:3px solid #ddd} code{font-size:8.5pt}"""


def main():
    html = markdown.markdown((HERE / "REPORT.md").read_text(encoding="utf-8"), extensions=["tables"])
    page = HERE / "REPORT.html"
    page.write_text(f"<!DOCTYPE html><meta charset='utf-8'><style>{CSS}</style>{html}", encoding="utf-8")
    browser = next(b for b in BROWSERS if Path(b).exists() or shutil.which(b))
    out = HERE / "REPORT.pdf"
    subprocess.run([browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={out}", page.as_uri()], check=True, capture_output=True)
    n = len(PdfReader(out).pages)
    print(f"wrote {out}: {n} pages" + ("  ** over the 10-page limit **" if n > 10 else ""))


if __name__ == "__main__":
    main()
