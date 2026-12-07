"""Executa download, autorotulagem, split, treino e teste do RetinaNet."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from baixar import DATASET

PASTA = Path(__file__).resolve().parent
YOLO = PASTA.parent / "yolo/runs/detect/arara_yolov8m_neg_exp2/weights/best.pt"


def gerar_relatorio(saida, arquitetura, comparar_yolo):
    treino = json.loads((saida / "treinamento.json").read_text(encoding="utf-8"))
    teste = json.loads((saida / "teste/comparacao.json").read_text(encoding="utf-8"))
    modelos = {arquitetura: teste[arquitetura]}
    if comparar_yolo:
        modelos["YOLOv8m"] = teste["yolov8m"]
    linhas = [
        "# Detecção de arara-azul no conjunto de teste",
        "",
        f"Foram avaliadas {teste[arquitetura]['imagens']} imagens reservadas antes do treino.",
        f"A medição usou {teste['gpu'] or teste['device']}, FP32 e lote de uma imagem.",
        "",
        "| Métrica | " + " | ".join(modelos) + " |",
        "|---|" + "---:|" * len(modelos),
    ]

    def percentual(valor):
        return f"{100 * valor:.2f}%"

    def linha(rotulo, obter):
        linhas.append(f"| {rotulo} | " + " | ".join(obter(m) for m in modelos.values()) + " |")

    linha("mAP@0,50 das caixas", lambda m: percentual(m["deteccao"]["map_50"]))
    linha("mAP@0,50–0,95 das caixas", lambda m: percentual(m["deteccao"]["map"]))
    linha("Precisão das caixas em IoU 0,50", lambda m: percentual(m["deteccao"]["precisao_iou50"]))
    linha("Revocação das caixas em IoU 0,50", lambda m: percentual(m["deteccao"]["recall_iou50"]))
    linha("F1 das caixas em IoU 0,50", lambda m: percentual(m["deteccao"]["f1_iou50"]))
    linha("Acurácia de presença", lambda m: percentual(m["presenca"]["acuracia"]))
    linha("Precisão de presença", lambda m: percentual(m["presenca"]["precisao"]))
    linha("Recall de presença", lambda m: percentual(m["presenca"]["recall"]))
    linha("F1 de presença", lambda m: percentual(m["presenca"]["f1"]))
    linha("Falsos positivos / falsos negativos", lambda m: f"{m['presenca']['fp']} / {m['presenca']['fn']}")
    linha("Latência média por imagem", lambda m: f"{m['latencia_media_ms']:.2f} ms")
    linha("Latência p95 por imagem", lambda m: f"{m['latencia_p95_ms']:.2f} ms")
    linha("FPS equivalente", lambda m: f"{m['fps_equivalente']:.2f}")
    linha("Parâmetros", lambda m: f"{m['parametros'] / 1e6:.2f} milhões")
    linha("Checkpoint em disco", lambda m: f"{m['checkpoint_mib']:.2f} MiB")
    if teste["gpu"]:
        linha("Pico de memória CUDA alocada", lambda m: f"{m['vram_pico_tensores_mib']:.2f} MiB")
    linhas.extend([
        "", "## Treinamento novo", "",
        f"Foram executadas {treino['epocas_executadas']} épocas e o checkpoint da época "
        f"{treino['melhor_epoca']} foi selecionado pelo mAP de validação.",
        f"O treino acumulou {treino['treino_total_s'] / 60:.1f} min e a validação "
        f"acumulou {treino['validacao_total_s'] / 60:.1f} min.",
    ])
    if treino["vram_treino_pico_mib"] is not None:
        linhas.append(f"O pico de memória CUDA alocada no treino foi {treino['vram_treino_pico_mib']:.2f} MiB.")
    linhas.extend([
        "", "As caixas de referência foram geradas pelo detector genérico de aves. "
        "A correspondência dessas caixas com o objeto real depende da qualidade da autorrotulagem.",
    ])
    if comparar_yolo:
        linhas.append("O split histórico de treino do YOLO está indisponível para verificar "
                      "sobreposição de observações com este teste.")
    caminho = saida / "relatorio.md"
    caminho.write_text("\n".join(linhas) + "\n", encoding="utf-8")
    print(f"Relatório salvo em {caminho}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--saida", type=Path)
    parser.add_argument("--arquitetura", choices=("retinanet", "fasterrcnn"), default="retinanet")
    parser.add_argument("--positivas", type=int, default=2000)
    parser.add_argument("--por-especie", type=int, default=80)
    parser.add_argument("--epocas", type=int, default=60)
    parser.add_argument("--batch", type=int, default=2)
    parser.add_argument("--pular-download", action="store_true")
    parser.add_argument("--pular-preparacao", action="store_true", help="Usa o split final já preparado")
    parser.add_argument("--comparar-yolo", action="store_true", help="Reavalia o YOLO existente no teste novo")
    parser.add_argument("--cinza", action="store_true")
    args = parser.parse_args()
    if args.saida is None:
        sufixo = "_cinza" if args.cinza else ""
        args.saida = PASTA / "runs" / (args.arquitetura + sufixo)
    if (args.saida / "epocas.csv").exists():
        parser.error("A saída já contém um treino. Indique outro diretório com --saida.")
    final = args.dataset / "final"
    if args.pular_preparacao and not (final / "data.yaml").is_file():
        parser.error(f"Split final ausente: {final}")
    if not args.pular_preparacao and final.exists():
        parser.error("Split já preparado. Use --pular-preparacao ou indique outro dataset.")
    if args.comparar_yolo and not YOLO.is_file():
        parser.error(f"Checkpoint YOLO ausente: {YOLO}")

    def rodar(script, *argumentos):
        comando = [sys.executable, "-u", str(PASTA / script), *map(str, argumentos)]
        print(f"\n=== {script} ===", flush=True)
        subprocess.run(comando, check=True, cwd=PASTA)

    dataset = args.dataset.resolve()
    saida = args.saida.resolve()
    if not args.pular_preparacao:
        if not args.pular_download:
            rodar("baixar.py", "--dataset", dataset, "--positivas", args.positivas,
                  "--por-especie", args.por_especie)
        rodar("autorotular.py", "--dataset", dataset)
        rodar("preparar_dataset.py", "--dataset", dataset)
    cor = ["--cinza"] if args.cinza else []
    rodar("treinar.py", "--dataset", dataset / "final", "--saida", saida, "--epocas", args.epocas,
          "--batch", args.batch, "--arquitetura", args.arquitetura, *cor)
    referencia = ["--yolo", YOLO] if args.comparar_yolo else []
    rodar("comparar.py", "--dataset", dataset / "final", "--split", "test", "--retina",
          saida / "best.pt", "--saida", saida / "teste", "--arquitetura", args.arquitetura,
          *referencia, *cor)
    gerar_relatorio(saida, args.arquitetura, args.comparar_yolo)


if __name__ == "__main__":
    main()
