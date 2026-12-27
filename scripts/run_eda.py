"""Executa Análise Exploratória de Dados (EDA) formal em um dataset/benchmark JSONL ou CSV."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from anjo_da_guarda.analytics import compute_dataset_eda, render_eda_markdown
from anjo_da_guarda.dataset import load_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Gera relatório formal de EDA (classes, registros, cenários, IQR e outliers)."
    )
    parser.add_argument("--input", required=True, help="Arquivo .jsonl ou .csv.")
    parser.add_argument("--output-md", default=None, help="Saída opcional em Markdown.")
    parser.add_argument("--output-json", default=None, help="Saída opcional em JSON.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = load_records(args.input)
    report = compute_dataset_eda(records)
    md = render_eda_markdown(report)
    print(md)

    if args.output_md:
        target = Path(args.output_md)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(md, encoding="utf-8")

    if args.output_json:
        target = Path(args.output_json)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
