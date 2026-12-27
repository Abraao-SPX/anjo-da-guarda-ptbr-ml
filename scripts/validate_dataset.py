"""Valida integridade, ausência de PII e balanceamento de datasets/benchmarks."""

from __future__ import annotations

import argparse
import sys

from anjo_da_guarda.dataset import load_records, validate_records


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Valida arquivos .jsonl ou .csv no padrão Anjo da Guarda PT-BR."
    )
    parser.add_argument("--input", required=True, help="Caminho do arquivo .jsonl ou .csv.")
    parser.add_argument(
        "--mode",
        choices=("dataset", "benchmark"),
        default="dataset",
        help="Perfil de validação (dataset completo ou benchmark adversarial).",
    )
    parser.add_argument(
        "--fail-on-warning",
        action="store_true",
        help="Retorna código de saída 1 caso existam avisos.",
    )
    parser.add_argument(
        "--strict-email-domains",
        action="store_true",
        help="Bloqueia inclusive domínios reservados RFC 2606 (.example/.test).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    records = load_records(args.input)
    report = validate_records(
        records,
        mode=args.mode,
        allow_example_domains=not args.strict_email_domains,
    )

    print(f"Arquivo: {args.input}")
    print(f"Total: {report.total_records} | Únicos: {report.unique_fingerprints}")
    print(
        f"Tamanho (palavras): min={report.min_words} | avg={report.avg_words} | max={report.max_words}"
    )
    print(f"Hard negatives em NORMAL: {report.hard_negatives_in_normal}")
    print("\nDistribuição por classe:")
    for label, count in report.class_counts.items():
        print(f"  - {label:22s}: {count}")

    if report.warnings:
        print("\nAvisos:", file=sys.stderr)
        for warning in report.warnings:
            print(f"  [WARN] {warning}", file=sys.stderr)

    if report.errors:
        print("\nErros bloqueantes:", file=sys.stderr)
        for error in report.errors:
            print(f"  [ERROR] {error}", file=sys.stderr)
        return 1

    if args.fail_on_warning and report.warnings:
        return 1

    print("\nValidação concluída com sucesso (0 erros).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
