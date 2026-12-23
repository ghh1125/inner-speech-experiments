"""Render the text and recorded responses as offline HTML, without external assets."""
from html import escape
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src/experiments/fig01_concept"))
from export_examples import examples

STYLE = """
body{font:16px/1.5 Arial,sans-serif;max-width:1500px;margin:2% auto;color:#203331;padding:0 18px}
h2{border-bottom:1px solid #cad8d3;padding-bottom:8px}h3{font-size:17px;margin:6px 0}
article{display:grid;grid-template-columns:34% 28% 38%;border-bottom:1px solid #cad8d3}
section{padding:12px 16px;overflow-wrap:anywhere} section:nth-child(2){background:#eff6f2}
section:nth-child(2) p{white-space:pre-wrap}strong{color:#176f63}p{margin:5px 0 12px}
small{color:#526461}
@media(max-width:830px){article{display:block}}@media print{article{break-inside:avoid}}
"""


def main():
    data = examples()
    out = ROOT / "build/plots/fig01"
    out.mkdir(parents=True, exist_ok=True)
    head = '<!doctype html><meta charset="utf-8"><title>Figure 1b</title><style>' + STYLE + '</style>'
    b = '<h2>b　Multilingual input, cross-model understanding</h2>'
    b += '<p>English · 中文 · Español　→　Qwen3.8-Flash　→　<strong>Inner-speech message</strong>　→　GPT-5.6-Luna　→　Answers</p>'
    for case in data["recorded"]:
        b += f'<article lang="{case["language"]}"><section><h3>Source narrative · {case["language"].upper()}</h3>'
        b += escape(case["source"]) + '</section><section><h3>Inner speech</h3><p>' + escape(case["message"]) + "</p></section>"
        b += "<section><h3>Questions and answers</h3>"
        for i, (question, answer) in enumerate(case["qa"], 1):
            b += f"<strong>Q{i}</strong> <b>{escape(question)}</b><p>{escape(answer)}</p>"
        b += "</section></article>"
    b += "<small>Short model names follow the figure. The JSON records retain the original model identifiers.</small>"
    (out / "fig01b.html").write_text(head + b, encoding="utf-8")


if __name__ == "__main__":
    main()
