"""Exporta checkpoint PyTorch (Hugging Face) para ONNX FP32 e ONNX INT8 com SHA-256."""

from __future__ import annotations

import argparse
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
        description="Converte modelo Transformer de classificação para ONNX FP32 + INT8 dinâmico."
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
        "--quant-arch",
        choices=("avx2", "avx512", "arm64"),
        default="avx2",
        help="Alvo de instrução para quantização dinâmica INT8.",
    )
    parser.add_argument(
        "--parity-benchmark",
        default="data/benchmarks/golden_adversarial_ptbr.jsonl",
        help="JSONL opcional para checar concordância FP32 vs INT8 e latência em CPU.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        from optimum.onnxruntime import ORTModelForSequenceClassification, ORTQuantizer
        from optimum.onnxruntime.configuration import AutoQuantizationConfig
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError(
            "Dependências de exportação ausentes. Instale: pip install -e '.[train]'"
        ) from exc

    src_dir = Path(args.model_dir)
    out_dir = Path(args.output_dir)
    tmp_fp32_dir = out_dir / "_tmp_fp32"
    tmp_int8_dir = out_dir / "_tmp_int8"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"1. Exportando {src_dir} para ONNX FP32...")
    ort_model = ORTModelForSequenceClassification.from_pretrained(str(src_dir), export=True)
    tokenizer = AutoTokenizer.from_pretrained(str(src_dir))
    ort_model.save_pretrained(str(tmp_fp32_dir))
    tokenizer.save_pretrained(str(tmp_fp32_dir))

    fp32_src = tmp_fp32_dir / "model.onnx"
    fp32_dst = out_dir / "model_fp32.onnx"
    shutil.copy2(fp32_src, fp32_dst)

    print(f"2. Aplicando quantização dinâmica INT8 ({args.quant_arch})...")
    quantizer = ORTQuantizer.from_pretrained(str(tmp_fp32_dir))
    if args.quant_arch == "avx512":
        qconfig = AutoQuantizationConfig.avx512_vnni(is_static=False, per_channel=False)
    elif args.quant_arch == "arm64":
        qconfig = AutoQuantizationConfig.arm64(is_static=False, per_channel=False)
    else:
        qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)

    quantizer.quantize(save_dir=str(tmp_int8_dir), quantization_config=qconfig)
    int8_src = tmp_int8_dir / "model_quantized.onnx"
    int8_dst = out_dir / "model_int8.onnx"
    shutil.copy2(int8_src, int8_dst)

    # Copia tokenizer.json e arquivos leves de configuração
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.txt",
        "special_tokens_map.json",
        "config.json",
        "calibration.json",
    ):
        cand = tmp_fp32_dir / filename
        if not cand.is_file():
            cand = src_dir / filename
        if cand.is_file():
            shutil.copy2(cand, out_dir / filename)

    export_taxonomy_json(out_dir / "taxonomy.json")
    _write_sha256(fp32_dst)
    _write_sha256(int8_dst)

    fp32_mb = fp32_dst.stat().st_size / (1024 * 1024)
    int8_mb = int8_dst.stat().st_size / (1024 * 1024)
    print(
        f"   FP32: {fp32_mb:.2f} MB | INT8: {int8_mb:.2f} MB ({fp32_mb / max(int8_mb, 1e-6):.2f}x menor)"
    )

    bench_path = Path(args.parity_benchmark)
    if bench_path.is_file():
        print("3. Verificando paridade FP32 vs INT8 e latência em CPU...")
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
            f"   Concordância FP32 vs INT8: {agree}/{len(samples)} ({agree / len(samples) * 100:.1f}%)"
        )
        print(f"   Latência média CPU: FP32={fp32_ms:.2f} ms/msg | INT8={int8_ms:.2f} ms/msg")

    shutil.rmtree(tmp_fp32_dir, ignore_errors=True)
    shutil.rmtree(tmp_int8_dir, ignore_errors=True)
    print(f"Exportação concluída em {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
