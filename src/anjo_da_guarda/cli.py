"""Interface de linha de comando (`anjo-da-guarda`)."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence

from anjo_da_guarda.dataset import load_records, validate_records
from anjo_da_guarda.inference import AnjoDaGuardaPredictor, heuristic_fallback
from anjo_da_guarda.taxonomy import TAXONOMY


def build_parser() -> argparse.ArgumentParser:
    """Constrói parser CLI com subcomandos analyze, validate e taxonomy."""
    parser = argparse.ArgumentParser(
        prog="anjo-da-guarda",
        description="CLI do Anjo da Guarda PT-BR (detecção probabilística de sinais de golpes).",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_analyze = sub.add_parser("analyze", help="Analisa uma mensagem e exibe sinais de risco.")
    p_analyze.add_argument("text", type=str, help="Mensagem em PT-BR a ser analisada.")
    p_analyze.add_argument("--model-dir", type=str, default=None, help="Diretório local ONNX.")
    p_analyze.add_argument("--repo-id", type=str, default=None, help="Repo HF com modelo ONNX.")
    p_analyze.add_argument(
        "--heuristic-only",
        action="store_true",
        help="Executa apenas o fallback heurístico local (zero downloads).",
    )
    p_analyze.add_argument("--json", action="store_true", help="Exibe saída em JSON estruturado.")

    p_validate = sub.add_parser("validate", help="Valida um dataset/benchmark (.jsonl ou .csv).")
    p_validate.add_argument("path", type=str, help="Caminho do arquivo .jsonl ou .csv.")
    p_validate.add_argument(
        "--mode",
        choices=("dataset", "benchmark"),
        default="dataset",
        help="Regras de validação a aplicar.",
    )

    sub.add_parser("taxonomy", help="Lista as 13 classes canônicas e níveis de risco.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Ponto de entrada da CLI."""
    args = build_parser().parse_args(argv)

    if args.command == "taxonomy":
        for item in TAXONOMY:
            print(f"{item.id:2d} | {item.name:22s} | {item.risk_tier:8s} | {item.display_name_pt}")
        return 0

    if args.command == "validate":
        records = load_records(args.path)
        report = validate_records(records, mode=args.mode)
        print(f"Registros: {report.total_records} (únicos: {report.unique_fingerprints})")
        print(f"Hard negatives em NORMAL: {report.hard_negatives_in_normal}")
        for warn in report.warnings:
            print(f"[AVISO] {warn}", file=sys.stderr)
        for err in report.errors:
            print(f"[ERRO] {err}", file=sys.stderr)
        return 0 if report.is_valid else 1

    if args.command == "analyze":
        if args.heuristic_only or (not args.model_dir and not args.repo_id):
            result = heuristic_fallback(args.text)
        else:
            predictor = AnjoDaGuardaPredictor(model_dir=args.model_dir, repo_id=args.repo_id)
            result = predictor.predict(args.text)

        if args.json:
            print(json.dumps(result.to_dict(), ensure_ascii=False, indent=2))
        else:
            print(f"Risco: {result.risk_tier} | Alerta: {'SIM' if result.should_alert else 'NÃO'}")
            print(
                f"Intenção provável: {result.display_name_pt} "
                f"({result.predicted_label} — {result.confidence_percent:.1f}%)"
            )
            print(f"Probabilidade agregada de risco: {result.scam_probability * 100:.1f}%")
            print(f"Resumo: {result.summary_pt}")
            print(f"Orientação: {result.guidance_pt}")
            active = result.signals.active_labels_pt()
            if active:
                print(f"Sinais estruturais: {', '.join(active)}")
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
