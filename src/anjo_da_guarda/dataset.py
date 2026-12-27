"""Utilidades de dataset: leitura/escrita JSONL, deduplicação, split por grupo e validação."""

from __future__ import annotations

import csv
import json
import random
import re
import zlib
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from anjo_da_guarda.pii import find_pii
from anjo_da_guarda.preprocessing import normalize_text, strip_accents
from anjo_da_guarda.taxonomy import LABELS

_ALNUM_WS_RE = re.compile(r"[^a-z0-9]+")
_MINHASH_PRIME = 4294967311  # menor primo > 2^32
# 16 funções de hash determinísticas (4 bandas × 4 hashes) para MinHash LSH O(N)
_MINHASH_SEEDS: tuple[tuple[int, int], ...] = tuple(
    (
        (0x9E3779B1 ^ (i * 0x85EBCA77)) & 0xFFFFFFFF | 1,
        (0xC2B2AE3D ^ (i * 0x27D4EB2F)) & 0xFFFFFFFF,
    )
    for i in range(1, 17)
)
_LSH_BANDS = 4
_LSH_ROWS = 4


@dataclass(frozen=True)
class DatasetRecord:
    """Registro canônico de exemplo rotulado."""

    id: str
    text: str
    label: str
    scenario_id: str = "unspecified"
    register: str = "whatsapp_informal"
    source: str = "synthetic"
    is_hard_negative: bool = False
    notes: str = ""

    def to_dict(self) -> dict[str, object]:
        """Converte o registro para dicionário serializável em JSONL."""
        data = asdict(self)
        if not data["notes"]:
            data.pop("notes")
        return data


@dataclass
class ValidationReport:
    """Relatório estruturado de integridade e qualidade de um dataset/benchmark."""

    total_records: int
    unique_fingerprints: int
    class_counts: dict[str, int]
    min_words: int
    max_words: int
    avg_words: float
    hard_negatives_in_normal: int
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Retorna True quando não existem erros bloqueantes."""
        return not self.errors


def text_fingerprint(text: str) -> str:
    """Fingerprint normalizado para detecção de duplicatas exatas."""
    lowered = strip_accents(normalize_text(text).lower())
    return _ALNUM_WS_RE.sub(" ", lowered).strip()


def char_ngrams(text: str, n: int = 4) -> frozenset[str]:
    """Gera n-gramas de caracteres para detecção rápida de quase-duplicatas."""
    fp = text_fingerprint(text)
    if len(fp) < n:
        return frozenset({fp}) if fp else frozenset()
    return frozenset(fp[i : i + n] for i in range(len(fp) - n + 1))


def jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    """Calcula similaridade de Jaccard entre dois conjuntos."""
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def _minhash_signature_from_hashes(base_hashes: frozenset[int]) -> tuple[int, ...]:
    """Calcula assinatura MinHash determinística de 16 hashes a partir de hashes inteiros."""
    if not base_hashes:
        return (0,) * len(_MINHASH_SEEDS)
    signature: list[int] = []
    for mult, offset in _MINHASH_SEEDS:
        min_val = _MINHASH_PRIME
        for bh in base_hashes:
            val = (bh * mult + offset) % _MINHASH_PRIME
            if val < min_val:
                min_val = val
        signature.append(min_val)
    return tuple(signature)


def _minhash_signature(grams: frozenset[str]) -> tuple[int, ...]:
    """Calcula assinatura MinHash determinística de 16 hashes a partir de n-gramas."""
    if not grams:
        return (0,) * len(_MINHASH_SEEDS)
    return _minhash_signature_from_hashes(
        frozenset(zlib.crc32(g.encode("utf-8")) & 0xFFFFFFFF for g in grams)
    )


def deduplicate_records(
    records: Sequence[DatasetRecord],
    *,
    jaccard_threshold: float = 0.82,
    ngram_size: int = 4,
    max_bucket_scan: int = 256,
) -> tuple[list[DatasetRecord], int]:
    """Remove duplicatas exatas e quase-duplicatas em tempo O(N) via MinHash LSH (4 bandas × 4 hashes)."""
    kept: list[DatasetRecord] = []
    seen_fp: set[str] = set()
    kept_hashes: list[frozenset[int]] = []
    kept_lens: list[int] = []
    band_buckets: list[dict[tuple[int, ...], list[int]]] = [
        defaultdict(list) for _ in range(_LSH_BANDS)
    ]
    removed = 0

    for rec in records:
        fp = text_fingerprint(rec.text)
        if not fp or fp in seen_fp:
            removed += 1
            continue

        if len(fp) < ngram_size:
            hash_set = frozenset({zlib.crc32(fp.encode("utf-8")) & 0xFFFFFFFF})
        else:
            hash_set = frozenset(
                zlib.crc32(fp[i : i + ngram_size].encode("utf-8")) & 0xFFFFFFFF
                for i in range(len(fp) - ngram_size + 1)
            )
        len_cur = len(hash_set)
        sig = _minhash_signature_from_hashes(hash_set)
        band_keys = [sig[b * _LSH_ROWS : (b + 1) * _LSH_ROWS] for b in range(_LSH_BANDS)]

        candidate_indices: set[int] = set()
        for b_idx, key in enumerate(band_keys):
            bucket = band_buckets[b_idx].get(key)
            if bucket:
                # Limita varredura em buckets gigantes (clusters patológicos de template)
                sample = bucket[-max_bucket_scan:] if len(bucket) > max_bucket_scan else bucket
                candidate_indices.update(sample)

        is_near_dup = False
        for idx in candidate_indices:
            other_len = kept_lens[idx]
            min_len = len_cur if len_cur < other_len else other_len
            max_len = other_len if len_cur < other_len else len_cur
            if max_len == 0 or (min_len / max_len) < jaccard_threshold:
                continue
            inter = len(hash_set & kept_hashes[idx])
            union = len_cur + other_len - inter
            if union > 0 and (inter / union) >= jaccard_threshold:
                is_near_dup = True
                break

        if is_near_dup:
            removed += 1
            continue

        new_idx = len(kept)
        seen_fp.add(fp)
        kept.append(rec)
        kept_hashes.append(hash_set)
        kept_lens.append(len_cur)
        for b_idx, key in enumerate(band_keys):
            band_buckets[b_idx][key].append(new_idx)

    return kept, removed


def load_jsonl(path: str | Path) -> list[DatasetRecord]:
    """Carrega registros de um arquivo `.jsonl`."""
    target = Path(path)
    records: list[DatasetRecord] = []
    with target.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            line = raw_line.strip()
            if not line:
                continue
            item = json.loads(line)
            if "text" not in item or "label" not in item:
                raise ValueError(f"Linha {line_no} em {target} sem campos obrigatórios text/label.")
            records.append(
                DatasetRecord(
                    id=str(item.get("id", f"row-{line_no}")),
                    text=str(item["text"]),
                    label=str(item["label"]),
                    scenario_id=str(item.get("scenario_id", "unspecified")),
                    register=str(item.get("register", "whatsapp_informal")),
                    source=str(item.get("source", "synthetic")),
                    is_hard_negative=bool(item.get("is_hard_negative", False)),
                    notes=str(item.get("notes", "")),
                )
            )
    return records


def load_records(path: str | Path) -> list[DatasetRecord]:
    """Carrega registros de `.jsonl` ou `.csv` (compatível com o CSV do BeyondTime)."""
    target = Path(path)
    if target.suffix.lower() == ".jsonl":
        return load_jsonl(target)
    if target.suffix.lower() == ".csv":
        records: list[DatasetRecord] = []
        with target.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader, start=1):
                text = row.get("text") or row.get("texto") or ""
                label = row.get("label") or ""
                if not text or not label:
                    continue
                records.append(
                    DatasetRecord(
                        id=str(row.get("id", f"csv-{idx}")),
                        text=text,
                        label=label,
                        scenario_id=str(row.get("scenario_id", "legacy_csv")),
                        register=str(row.get("register", "unknown")),
                        source=str(row.get("source", "csv")),
                        is_hard_negative=str(row.get("is_hard_negative", "")).lower() == "true",
                    )
                )
        return records
    raise ValueError(f"Formato não suportado: {target.suffix}. Use .jsonl ou .csv.")


def save_jsonl(records: Iterable[DatasetRecord], path: str | Path) -> Path:
    """Grava registros em arquivo `.jsonl` (UTF-8)."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec.to_dict(), ensure_ascii=False) + "\n")
    return target


def group_stratified_split(
    records: Sequence[DatasetRecord],
    *,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[DatasetRecord], list[DatasetRecord], list[DatasetRecord]]:
    """Divide em train/validation/test minimizando vazamento de cenários e garantindo zero overlap.

    Quando uma classe possui >= 3 cenários distintos (`scenario_id`), cenários inteiros são
    alocados juntos para impedir que templates semelhantes apareçam no treino e no teste.
    Caso contrário, realiza split estratificado simples por fingerprint único.
    """
    if not (0.0 < val_ratio < 0.5 and 0.0 < test_ratio < 0.5 and val_ratio + test_ratio < 0.8):
        raise ValueError("Proporções inválidas para val_ratio/test_ratio.")

    rng = random.Random(seed)
    by_label: dict[str, list[DatasetRecord]] = defaultdict(list)
    for rec in records:
        by_label[rec.label].append(rec)

    train: list[DatasetRecord] = []
    val: list[DatasetRecord] = []
    test: list[DatasetRecord] = []

    for label in sorted(by_label):
        items = by_label[label]
        by_group: dict[str, list[DatasetRecord]] = defaultdict(list)
        for item in items:
            by_group[item.scenario_id].append(item)

        if len(by_group) >= 3:
            groups = sorted(by_group)
            rng.shuffle(groups)
            n_val_groups = max(1, round(len(groups) * val_ratio))
            n_test_groups = max(1, round(len(groups) * test_ratio))
            # Mantém ao menos 1 grupo no treino
            while n_val_groups + n_test_groups >= len(groups):
                if n_val_groups >= n_test_groups and n_val_groups > 1:
                    n_val_groups -= 1
                elif n_test_groups > 1:
                    n_test_groups -= 1
                else:
                    break
            test_groups = set(groups[:n_test_groups])
            val_groups = set(groups[n_test_groups : n_test_groups + n_val_groups])
            for grp in groups:
                if grp in test_groups:
                    test.extend(by_group[grp])
                elif grp in val_groups:
                    val.extend(by_group[grp])
                else:
                    train.extend(by_group[grp])
        else:
            shuffled = list(items)
            rng.shuffle(shuffled)
            n_total = len(shuffled)
            n_test = max(1, round(n_total * test_ratio)) if n_total >= 5 else 0
            n_val = max(1, round(n_total * val_ratio)) if n_total >= 5 else 0
            test.extend(shuffled[:n_test])
            val.extend(shuffled[n_test : n_test + n_val])
            train.extend(shuffled[n_test + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def stratified_split(
    records: Sequence[DatasetRecord],
    *,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    seed: int = 42,
) -> tuple[list[DatasetRecord], list[DatasetRecord], list[DatasetRecord]]:
    """Divide em train/validation/test estratificando por `(label, scenario_id)`.

    Garante que todos os cenários (incluindo todos os hard negatives de `NORMAL`) apareçam
    proporcionalmente no treino, na validação e no teste, com zero sobreposição de texto.
    """
    if not (0.0 < val_ratio < 0.5 and 0.0 < test_ratio < 0.5 and val_ratio + test_ratio < 0.8):
        raise ValueError("Proporções inválidas para val_ratio/test_ratio.")

    rng = random.Random(seed)
    by_stratum: dict[tuple[str, str], list[DatasetRecord]] = defaultdict(list)
    seen_fp: set[str] = set()
    for rec in records:
        fp = text_fingerprint(rec.text)
        if not fp or fp in seen_fp:
            continue
        seen_fp.add(fp)
        by_stratum[(rec.label, rec.scenario_id)].append(rec)

    train: list[DatasetRecord] = []
    val: list[DatasetRecord] = []
    test: list[DatasetRecord] = []

    for key in sorted(by_stratum):
        items = list(by_stratum[key])
        rng.shuffle(items)
        n_total = len(items)
        if n_total >= 5:
            n_val = max(1, round(n_total * val_ratio))
            n_test = max(1, round(n_total * test_ratio))
            while n_val + n_test >= n_total:
                if n_val >= n_test and n_val > 1:
                    n_val -= 1
                elif n_test > 1:
                    n_test -= 1
                else:
                    break
        elif n_total >= 3:
            n_val = 1
            n_test = 1
        else:
            n_val = 0
            n_test = 0

        test.extend(items[:n_test])
        val.extend(items[n_test : n_test + n_val])
        train.extend(items[n_test + n_val :])

    rng.shuffle(train)
    rng.shuffle(val)
    rng.shuffle(test)
    return train, val, test


def validate_records(
    records: Sequence[DatasetRecord],
    *,
    mode: str = "dataset",
    allow_example_domains: bool = True,
) -> ValidationReport:
    """Valida schema, 13 classes, PII zero, duplicatas e distribuição estatística."""
    errors: list[str] = []
    warnings: list[str] = []
    valid_labels = set(LABELS)
    class_counts: Counter[str] = Counter()
    seen_fp: set[str] = set()
    word_counts: list[int] = []
    hard_neg_normal = 0
    dup_count = 0
    pii_violations = 0

    for rec in records:
        if not rec.text or not rec.text.strip():
            errors.append(f"Registro {rec.id} possui texto vazio.")
            continue
        if rec.label not in valid_labels:
            errors.append(f"Registro {rec.id} possui classe inválida: {rec.label!r}.")
        else:
            class_counts[rec.label] += 1
            if rec.label == "NORMAL" and rec.is_hard_negative:
                hard_neg_normal += 1

        fp = text_fingerprint(rec.text)
        if fp in seen_fp:
            dup_count += 1
        else:
            seen_fp.add(fp)

        matches = find_pii(rec.text, allow_example_domains=allow_example_domains)
        if matches:
            pii_violations += 1
            kinds = ",".join(sorted({m.kind for m in matches}))
            errors.append(f"Possível PII ({kinds}) detectado no registro {rec.id}.")

        words = normalize_text(rec.text).split()
        word_counts.append(len(words))

    if dup_count > 0:
        errors.append(f"Encontradas {dup_count} duplicata(s) exata(s) por fingerprint.")

    missing_labels = [lbl for lbl in LABELS if class_counts[lbl] == 0]
    if missing_labels:
        errors.append(f"Classes ausentes: {', '.join(missing_labels)}.")

    if mode == "benchmark":
        if hard_neg_normal < 5:
            warnings.append(
                f"Poucos hard negatives em NORMAL ({hard_neg_normal}); recomendado >= 5."
            )
    elif records:
        min_cls = min(class_counts[lbl] for lbl in LABELS if class_counts[lbl] > 0)
        max_cls = max(class_counts.values())
        if min_cls > 0 and max_cls / min_cls > 6.0:
            warnings.append(f"Desbalanceamento alto entre classes: min={min_cls}, max={max_cls}.")
        if class_counts["NORMAL"] > 0 and hard_neg_normal / class_counts["NORMAL"] < 0.25:
            warnings.append(
                "Proporção de hard negatives em NORMAL abaixo de 25%; recomendado >= 25%."
            )

    if pii_violations > 0:
        warnings.append(f"Total de registros com possível PII: {pii_violations}.")

    return ValidationReport(
        total_records=len(records),
        unique_fingerprints=len(seen_fp),
        class_counts={lbl: class_counts[lbl] for lbl in LABELS},
        min_words=min(word_counts) if word_counts else 0,
        max_words=max(word_counts) if word_counts else 0,
        avg_words=round(sum(word_counts) / len(word_counts), 2) if word_counts else 0.0,
        hard_negatives_in_normal=hard_neg_normal,
        errors=errors,
        warnings=warnings,
    )
