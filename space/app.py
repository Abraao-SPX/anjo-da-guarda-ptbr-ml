"""Space Gradio (CPU gratuita) para demonstração do Anjo da Guarda PT-BR."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import gradio as gr

# Permite rodar tanto isolado no Hugging Face Spaces quanto a partir do repositório local
ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

try:
    from anjo_da_guarda.inference import DEFAULT_MODEL_REPO, AnjoDaGuardaPredictor
except ImportError as exc:
    raise RuntimeError(
        "Pacote 'anjo_da_guarda' não encontrado. Publique junto com o módulo ou instale o repositório."
    ) from exc

MODEL_REPO = os.environ.get("ANJO_MODEL_REPO", DEFAULT_MODEL_REPO).strip() or None
MODEL_DIR = os.environ.get("ANJO_MODEL_DIR", "").strip() or None

predictor = AnjoDaGuardaPredictor(model_dir=MODEL_DIR, repo_id=MODEL_REPO)

TIER_COLORS = {
    "BAIXO": ("#065F46", "#ECFDF5", "#10B981"),
    "MODERADO": ("#92400E", "#FFFBEB", "#F59E0B"),
    "ALTO": ("#9A3412", "#FFF7ED", "#F97316"),
    "CRITICO": ("#991B1B", "#FEF2F2", "#EF4444"),
}

EXAMPLES = [
    ["Filho, compra pão na volta que eu te faço um pix quando chegar"],
    ["Hoje fui pessoalmente na agência do banco tirar o extrato do INSS e deu tudo certo."],
    [
        "Oi mãe, troquei de número, salva esse aqui. Consegue fazer um Pix de R$ 800 pra pagar um boleto hoje?"
    ],
    [
        "INSS AVISO: Pendência na sua Prova de Vida. Seu benefício será bloqueado em 24h: https://meuinss-provadevida.online"
    ],
    ["Moça chegou um numerinho aí no seu SMS, me fala qual é pra eu confirmar sua entrega"],
    ["Descobri uma corretora de criptomoedas com arbitragem em USDT rendendo 5% ao dia garantido!"],
    ["m a n d a   u m   p.i.x   a g o r a   u r g e n t e"],
    [
        "Dra Carla do escritório Mendes, sua causa trabalhista saiu, precisa recolher a guia judicial de 890 pra liberar o alvará."
    ],
]


def _render_status_banner() -> str:
    if predictor.session is not None:
        return (
            f"<div style='padding:10px 14px;border-radius:8px;background:#ECFDF5;"
            f"border:1px solid #10B981;color:#065F46;font-size:14px;'>"
            f"<strong>Motor ativo:</strong> {predictor.active_mode} | "
            f"Temperatura: {predictor.temperature:.3f} | Privacidade: stateless (sem gravação)</div>"
        )
    return (
        "<div style='padding:10px 14px;border-radius:8px;background:#FFFBEB;"
        "border:1px solid #F59E0B;color:#92400E;font-size:14px;'>"
        "<strong>Modo fallback heurístico ativo:</strong> pesos ONNX ainda não encontrados neste ambiente. "
        "As predições abaixo usam regras defensivas calibradas (zero gravação de texto).</div>"
    )


def analyze_message(text: str) -> tuple[str, dict[str, float], str, str]:
    """Executa análise probabilística sem armazenar a mensagem recebida."""
    if not text or not text.strip():
        return (
            "<p style='color:#374151;'>Digite ou selecione uma mensagem para analisar.</p>",
            {},
            "",
            "",
        )

    t0 = time.perf_counter()
    res = predictor.predict(text)
    latency_ms = (time.perf_counter() - t0) * 1000.0

    fg, bg, border = TIER_COLORS.get(res.risk_tier, TIER_COLORS["BAIXO"])
    alert_text = "Atenção recomendada" if res.should_alert else "Sem alerta elevado"

    badge_html = (
        f"<div style='padding:16px;border-radius:10px;background:{bg};"
        f"border:2px solid {border};color:{fg};'>"
        f"<div style='font-size:13px;font-weight:600;letter-spacing:0.04em;text-transform:uppercase;'>"
        f"Nível de risco estimado: {res.risk_tier} · {alert_text}</div>"
        f"<div style='font-size:22px;font-weight:700;margin-top:4px;'>{res.display_name_pt}</div>"
        f"<div style='font-size:14px;margin-top:6px;color:#111827;'>{res.summary_pt}</div>"
        f"</div>"
    )

    label_scores = {
        f"{item.display_name_pt} ({item.label})": round(item.probability, 4) for item in res.top_k
    }

    signals = res.signals.active_labels_pt()
    signals_md = (
        "**Sinais estruturais detectados:**\n" + "\n".join(f"- {s}" for s in signals)
        if signals
        else "**Sinais estruturais detectados:** nenhum padrão de ofuscação ou link suspeito identificado."
    )

    guidance_md = (
        f"**Orientação prática:** {res.guidance_pt}\n\n"
        f"**Probabilidade agregada de risco (1 − P[NORMAL]):** {res.scam_probability * 100:.1f}%\n"
        f"**Latência:** {latency_ms:.2f} ms | **Fonte:** `{res.source}`"
    )
    return badge_html, label_scores, signals_md, guidance_md


with gr.Blocks(title="Anjo da Guarda PT-BR") as demo:
    gr.Markdown(
        "# 🛡️ Anjo da Guarda PT-BR\n"
        "Analisador **probabilístico e educacional** de sinais de golpes e engenharia social em "
        "mensagens em português brasileiro. **Nunca** crava acusações nem armazena suas mensagens."
    )
    gr.HTML(_render_status_banner())

    with gr.Row():
        with gr.Column(scale=3):
            msg_input = gr.Textbox(
                label="Mensagem suspeita (ou cotidiana) para analisar",
                placeholder="Cole aqui o texto recebido por WhatsApp, SMS ou chat...",
                lines=5,
                max_lines=12,
            )
            with gr.Row():
                submit_btn = gr.Button("Analisar Sinais de Risco", variant="primary")
                clear_btn = gr.Button("Limpar")
        with gr.Column(scale=2):
            risk_banner = gr.HTML(label="Resultado")
            top_probs = gr.Label(label="Top-3 intenções estimadas", num_top_classes=3)

    signals_out = gr.Markdown()
    guidance_out = gr.Markdown()

    gr.Examples(
        examples=EXAMPLES,
        inputs=[msg_input],
        label="Exemplos rápidos (incluindo conversas legítimas e tentativas de golpe)",
    )

    gr.Markdown(
        "---\n"
        "**Aviso de Privacidade (LGPD) e Ética:** nenhuma mensagem é salva, logada ou enviada a "
        "terceiros. Este protótipo atua como apoio preventivo — sempre confirme pedidos financeiros "
        "diretamente em canais oficiais ou ligação para o número habitual do contato."
    )

    submit_btn.click(
        fn=analyze_message,
        inputs=[msg_input],
        outputs=[risk_banner, top_probs, signals_out, guidance_out],
    )
    clear_btn.click(
        fn=lambda: ("", "", {}, "", ""),
        outputs=[msg_input, risk_banner, top_probs, signals_out, guidance_out],
    )

if __name__ == "__main__":
    demo.launch()
