"""Publica Model, Dataset e Space do Anjo da Guarda PT-BR no Hugging Face Hub."""

from __future__ import annotations

import argparse
import getpass
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_REPO = "Abraao-SPX/anjo-da-guarda-ptbr"
DEFAULT_DATASET_REPO = "Abraao-SPX/anjo-da-guarda-ptbr-dataset"
DEFAULT_SPACE_REPO = "Abraao-SPX/anjo-da-guarda-ptbr-demo"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Publica Model, Dataset e/ou Space no Hugging Face Hub com segurança."
    )
    parser.add_argument(
        "--only",
        choices=("all", "model", "dataset", "space"),
        default="all",
        help="Seleciona qual artefato publicar.",
    )
    parser.add_argument("--model-repo", default=DEFAULT_MODEL_REPO)
    parser.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO)
    parser.add_argument("--space-repo", default=DEFAULT_SPACE_REPO)
    parser.add_argument(
        "--model-dir",
        default=None,
        help="Diretório local contendo model_int8.onnx / safetensors / calibration.json.",
    )
    parser.add_argument(
        "--dataset-dir",
        default=None,
        help="Diretório local contendo train/validation/test (.parquet ou .jsonl).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Valida os arquivos e imprime o plano de upload sem acessar a API.",
    )
    return parser


def _collect_plan(args: argparse.Namespace) -> list[tuple[str, str, Path, str]]:
    """Retorna lista de (repo_id, repo_type, local_path, remote_path)."""
    plan: list[tuple[str, str, Path, str]] = []

    if args.only in ("all", "model"):
        card = REPO_ROOT / "docs" / "HF_MODEL_CARD.md"
        if not card.is_file():
            raise FileNotFoundError(f"Model Card ausente: {card}")
        plan.append((args.model_repo, "model", card, "README.md"))
        if args.model_dir:
            mdir = Path(args.model_dir)
            for fname in (
                "model_int8.onnx",
                "model_int8.onnx.sha256",
                "model_fp32.onnx",
                "model_fp32.onnx.sha256",
                "model.safetensors",
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "vocab.txt",
                "special_tokens_map.json",
                "calibration.json",
                "taxonomy.json",
            ):
                candidate = mdir / fname
                if candidate.is_file():
                    plan.append((args.model_repo, "model", candidate, fname))

    if args.only in ("all", "dataset"):
        dcard = REPO_ROOT / "docs" / "HF_DATASET_CARD.md"
        if not dcard.is_file():
            raise FileNotFoundError(f"Data Card ausente: {dcard}")
        plan.append((args.dataset_repo, "dataset", dcard, "README.md"))
        gold = REPO_ROOT / "data" / "benchmarks" / "golden_adversarial_ptbr.jsonl"
        if gold.is_file():
            plan.append(
                (args.dataset_repo, "dataset", gold, "benchmarks/golden_adversarial_ptbr.jsonl")
            )
        blind = REPO_ROOT / "data" / "benchmarks" / "blind_stress_ptbr.jsonl"
        if blind.is_file():
            plan.append((args.dataset_repo, "dataset", blind, "benchmarks/blind_stress_ptbr.jsonl"))
        blind = REPO_ROOT / "data" / "benchmarks" / "blind_stress_ptbr.jsonl"
        if blind.is_file():
            plan.append((args.dataset_repo, "dataset", blind, "benchmarks/blind_stress_ptbr.jsonl"))
        scenarios = REPO_ROOT / "data" / "scenarios" / "scam_scenarios_ptbr.json"
        if scenarios.is_file():
            plan.append(
                (args.dataset_repo, "dataset", scenarios, "scenarios/scam_scenarios_ptbr.json")
            )
        if args.dataset_dir:
            ddir = Path(args.dataset_dir)
            for path in sorted(ddir.glob("*")):
                if path.is_file() and path.suffix in (".parquet", ".jsonl"):
                    plan.append((args.dataset_repo, "dataset", path, f"data/{path.name}"))

    if args.only in ("all", "space"):
        space_dir = REPO_ROOT / "space"
        for fname in ("README.md", "app.py", "requirements.txt"):
            candidate = space_dir / fname
            if not candidate.is_file():
                raise FileNotFoundError(f"Arquivo do Space ausente: {candidate}")
            plan.append((args.space_repo, "space", candidate, fname))

    return plan


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    plan = _collect_plan(args)

    if args.dry_run:
        print(f"[DRY-RUN] {len(plan)} arquivo(s) planejado(s) para publicação:")
        for repo_id, repo_type, local_path, remote_path in plan:
            size_kb = local_path.stat().st_size / 1024.0
            print(
                f"  [{repo_type:7s}] {repo_id} :: {local_path.name} -> {remote_path} ({size_kb:.1f} KB)"
            )
        return 0

    try:
        from huggingface_hub import HfApi
    except ImportError:
        print(
            "Erro: pacote 'huggingface_hub' não instalado. Instale com: pip install huggingface_hub",
            file=sys.stderr,
        )
        return 1

    hf_token = os.getenv("HF_TOKEN") or getpass.getpass("Cole seu HF_TOKEN (Write): ").strip()
    if not hf_token:
        print("Erro: HF_TOKEN vazio. Operação cancelada.", file=sys.stderr)
        return 1

    api = HfApi(token=hf_token)
    created: set[tuple[str, str]] = set()
    for repo_id, repo_type, local_path, remote_path in plan:
        key = (repo_id, repo_type)
        if key not in created:
            kwargs = {"space_sdk": "gradio"} if repo_type == "space" else {}
            api.create_repo(
                repo_id=repo_id,
                repo_type=repo_type,
                exist_ok=True,
                private=False,
                **kwargs,
            )
            created.add(key)
        print(f"Enviando [{repo_type}] {repo_id} :: {remote_path}...")
        api.upload_file(
            path_or_fileobj=str(local_path),
            path_in_repo=remote_path,
            repo_id=repo_id,
            repo_type=repo_type,
            commit_message=f"feat: publica {remote_path}",
        )

    print("\nPublicação finalizada com sucesso!")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
