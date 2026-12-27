"""Exporta checkpoint PyTorch (Hugging Face) para ONNX FP32 e ONNX INT8 com SHA-256."""

from __future__ import annotations

import argparse
import inspect
import shutil
import time
from pathlib import Path

from anjo_da_guarda.dataset import load_records
from anjo_da_guarda.inference import AnjoDaGuardaPredictor, compute_sha256
from anjo_da_guarda.taxonomy import export_taxonomy_json


def _write_sha256(file_path: Path) -> Path:
    digest = compute_sha256(file_path)
    out = Path(f"{file_path}.sha256")
    out.write_text(f"{digest}  {file_path.name}\n", encoding="utf-8")
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Converte modelo Transformer de classificação para ONNX FP32 + INT8 dinâmico (sem optimum/diffusers)."
    )
    parser.add_argument(
        "--model-dir",
        required=True,
        help="Diretório do checkpoint Hugging Face salvo pelo treino.",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Diretório de saída para model_fp32.onnx, model_int8.onnx e metadados.",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=192,
        help="Comprimento máximo usado no dummy input para exportação ONNX.",
    )
    parser.add_argument(
        "--parity-benchmark",
        default="data/benchmarks/golden_adversarial_ptbr.jsonl",
        help="JSONL opcional para checar concordância FP32 vs INT8 e latência em CPU.",
    )
    parser.add_argument(
        "--quant-arch",
        choices=("avx2", "avx512", "arm64"),
        default="avx2",
        help="Mantido por compatibilidade de CLI (quantização dinâmica QInt8 usa ORT padrão).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import onnxruntime as ort  # noqa: F401
        import torch
        import torch.nn as nn
        from onnxruntime.quantization import QuantType, quantize_dynamic
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Dependências de exportação ausentes. Instale: pip install -e '.[train]'"
        ) from exc

    src_dir = Path(args.model_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. Carregando checkpoint PyTorch de {src_dir} em CPU...")
    tokenizer = AutoTokenizer.from_pretrained(str(src_dir))
    base_model = AutoModelForSequenceClassification.from_pretrained(str(src_dir))
    base_model.eval()
    base_model.cpu()

    sample_text = "Teste de exportação ONNX do Anjo da Guarda PT-BR."
    encoded = tokenizer(
        sample_text,
        return_tensors="pt",
        truncation=True,
        max_length=args.max_length,
        padding="max_length",
    )
    use_token_type_ids = "token_type_ids" in encoded

    class _LogitsWrapper(nn.Module):
        def __init__(self, inner: nn.Module, with_type_ids: bool) -> None:
            super().__init__()
            self.inner = inner
            self.with_type_ids = with_type_ids

        def forward(
            self,
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor,
            token_type_ids: torch.Tensor | None = None,
        ) -> torch.Tensor:
            kwargs: dict[str, torch.Tensor] = {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }
            if self.with_type_ids and token_type_ids is not None:
                kwargs["token_type_ids"] = token_type_ids
            return self.inner(**kwargs).logits

    wrapper = _LogitsWrapper(base_model, use_token_type_ids).eval()
    if use_token_type_ids:
        dummy_args: tuple[torch.Tensor, ...] = (
            encoded["input_ids"],
            encoded["attention_mask"],
            encoded["token_type_ids"],
        )
        input_names = ["input_ids", "attention_mask", "token_type_ids"]
        dynamic_axes = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "token_type_ids": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        }
    else:
        dummy_args = (encoded["input_ids"], encoded["attention_mask"])
        input_names = ["input_ids", "attention_mask"]
        dynamic_axes = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            "attention_mask": {0: "batch_size", 1: "sequence_length"},
            "logits": {0: "batch_size"},
        }

    fp32_dst = out_dir / "model_fp32.onnx"
    export_kwargs: dict[str, object] = {
        "input_names": input_names,
        "output_names": ["logits"],
        "dynamic_axes": dynamic_axes,
        "opset_version": 17,
        "do_constant_folding": True,
    }
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        export_kwargs["dynamo"] = False

    print(f"2. Exportando para {fp32_dst} (opset 17, sem optimum/diffusers)...")
    with torch.no_grad():
        torch.onnx.export(wrapper, dummy_args, str(fp32_dst), **export_kwargs)

    int8_dst = out_dir / "model_int8.onnx"
    print(f"3. Aplicando quantização dinâmica INT8 em {int8_dst}...")
    quantize_dynamic(
        model_input=str(fp32_dst),
        model_output=str(int8_dst),
        weight_type=QuantType.QInt8,
    )

    # Salva tokenizer.json e demais arquivos leves de configuração
    tokenizer.save_pretrained(str(out_dir))
    for filename in (
        "config.json",
        "calibration.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "special_tokens_map.json",
    ):
        cand = src_dir / filename
        dst = out_dir / filename
        if cand.is_file() and not dst.is_file():
            shutil.copy2(cand, dst)

    export_taxonomy_json(out_dir / "taxonomy.json")
    _write_sha256(fp32_dst)
    _write_sha256(int8_dst)

    fp32_mb = fp32_dst.stat().st_size / (1024 * 1024)
    int8_mb = int8_dst.stat().st_size / (1024 * 1024)
    print(
        f"   FP32: {fp32_mb:.2f} MB | INT8: {int8_mb:.2f} MB "
        f"({fp32_mb / max(int8_mb, 1e-6):.2f}x menor)"
    )

    bench_path = Path(args.parity_benchmark)
    if bench_path.is_file():
        print("4. Verificando paridade FP32 vs INT8 e latência em CPU...")
        samples = [r.text for r in load_records(bench_path)[:50]]
        pred_fp32 = AnjoDaGuardaPredictor(model_dir=out_dir, prefer_int8=False)
        pred_int8 = AnjoDaGuardaPredictor(model_dir=out_dir, prefer_int8=True)

        t0 = time.perf_counter()
        res_fp32 = [pred_fp32.predict(t) for t in samples]
        fp32_ms = (time.perf_counter() - t0) * 1000.0 / len(samples)

        t0 = time.perf_counter()
        res_int8 = [pred_int8.predict(t) for t in samples]
        int8_ms = (time.perf_counter() - t0) * 1000.0 / len(samples)

        agree = sum(
            1
            for a, b in zip(res_fp32, res_int8, strict=True)
            if a.predicted_label == b.predicted_label
        )
        print(
            f"   Concordância FP32 vs INT8: {agree}/{len(samples)} "
            f"({agree / len(samples) * 100:.1f}%)"
        )
        print(f"   Latência média CPU: FP32={fp32_ms:.2f} ms/msg | INT8={int8_ms:.2f} ms/msg")

    print(f"Exportação concluída com sucesso em {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
