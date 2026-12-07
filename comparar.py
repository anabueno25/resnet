"""Avalia o RetinaNet-ResNet50-FPN v2 e, opcionalmente, o YOLOv8."""

import argparse
import csv
import json
import os
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch
import torch._dynamo  # Inicializa o PyTorch antes do Torchvision neste ambiente Windows.
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection import fasterrcnn_resnet50_fpn_v2, retinanet_resnet50_fpn_v2
from torchvision.transforms.functional import to_tensor

ROOT = Path(__file__).resolve().parents[1]
EXTENSOES = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
TAMANHO = 640
MAX_CAIXAS = 100
CONFIANCA_AP = 0.001
IOU_NMS = 0.3


def imagens_em(pasta):
    arquivos = sorted(p for p in pasta.iterdir() if p.suffix.lower() in EXTENSOES and p.is_file())
    if not arquivos:
        raise ValueError(f"Nenhuma imagem em {pasta}")
    return arquivos


def ler_alvo(rotulo, tamanho):
    largura, altura = tamanho
    caixas = []
    if rotulo.is_file():
        for linha in rotulo.read_text(encoding="utf-8-sig").splitlines():
            if not linha.strip():
                continue
            classe, x, y, w, h = map(float, linha.split())
            if classe != 0:
                raise ValueError(f"Classe inesperada em {rotulo}: {classe}")
            x1 = max(0, (x - w / 2) * largura)
            y1 = max(0, (y - h / 2) * altura)
            x2 = min(largura, (x + w / 2) * largura)
            y2 = min(altura, (y + h / 2) * altura)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(f"Caixa inválida em {rotulo}: {linha}")
            caixas.append([x1, y1, x2, y2])
    return {
        "boxes": torch.tensor(caixas, dtype=torch.float32).reshape(-1, 4),
        "labels": torch.zeros(len(caixas), dtype=torch.int64),
    }


def carregar_resnet(pesos, device, arquitetura="retinanet"):
    opcoes = dict(weights=None, weights_backbone=None, num_classes=2,
                  min_size=TAMANHO, max_size=TAMANHO)
    if arquitetura == "retinanet":
        modelo = retinanet_resnet50_fpn_v2(
            **opcoes, score_thresh=CONFIANCA_AP, nms_thresh=IOU_NMS,
        )
    else:
        modelo = fasterrcnn_resnet50_fpn_v2(
            **opcoes, box_score_thresh=CONFIANCA_AP, box_nms_thresh=IOU_NMS,
        )
    modelo.load_state_dict(torch.load(pesos, map_location="cpu", weights_only=True))
    modelo.to(device).eval()

    def prever(imagem):
        entrada = to_tensor(imagem.resize((TAMANHO, TAMANHO))).to(device)
        saida = modelo([entrada])[0]
        arara = saida["labels"] == 1
        caixas, scores = saida["boxes"][arara], saida["scores"][arara]
        classes = torch.zeros_like(saida["labels"][arara])
        escala = caixas.new_tensor(imagem.size * 2) / TAMANHO
        return {"boxes": caixas[:MAX_CAIXAS] * escala, "scores": scores[:MAX_CAIXAS], "labels": classes[:MAX_CAIXAS]}

    return modelo, prever


def carregar_yolo(pesos, device):
    configuracao = ROOT / "resnet/.config"
    configuracao.mkdir(exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(configuracao))
    from ultralytics import YOLO

    modelo = YOLO(str(pesos))
    classe = next(i for i, nome in modelo.names.items() if nome == "arara_azul")

    def prever(imagem):
        saida = modelo.predict(
            imagem, imgsz=TAMANHO, conf=CONFIANCA_AP, iou=IOU_NMS,
            max_det=MAX_CAIXAS, classes=[classe], device=str(device),
            rect=False, verbose=False,
        )[0].boxes
        return {"boxes": saida.xyxy, "scores": saida.conf, "labels": torch.zeros_like(saida.cls, dtype=torch.int64)}

    return modelo.model, prever


def salvar_imagem(imagem, predicao, confianca, caminho):
    desenho = ImageDraw.Draw(imagem)
    for caixa, score in zip(predicao["boxes"].tolist(), predicao["scores"].tolist()):
        if score >= confianca:
            desenho.rectangle(caixa, outline="lime", width=3)
            desenho.text((caixa[0], max(0, caixa[1] - 14)), f"arara_azul {score:.2f}", fill="lime", stroke_width=1)
    imagem.save(caminho)


def metricas_presenca(linhas):
    real = np.array([linha["arara_real"] for linha in linhas])
    previsto = np.array([linha["arara_prevista"] for linha in linhas])
    tp = int((real & previsto).sum())
    fp = int((~real & previsto).sum())
    fn = int((real & ~previsto).sum())
    tn = int((~real & ~previsto).sum())
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "acuracia": (tp + tn) / len(linhas),
        "precisao": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
    }


def registros_coco(deteccoes, imagem_id):
    for indice, (x1, y1, x2, y2) in enumerate(deteccoes["boxes"].tolist()):
        registro = {"image_id": imagem_id, "category_id": 1, "bbox": [x1, y1, x2-x1, y2-y1]}
        if "scores" in deteccoes:
            registro["score"] = float(deteccoes["scores"][indice])
        else:
            registro.update(area=(x2-x1)*(y2-y1), iscrowd=0)
        yield registro


def metricas_caixas(total, anotacoes, previsoes, confianca=None):
    dataset = {
        "images": [{"id": i} for i in range(total)],
        "categories": [{"id": 1, "name": "arara_azul"}],
    }
    real = COCO()
    real.dataset = {
        **dataset, "annotations": [dict(anotacao, id=i) for i, anotacao in enumerate(anotacoes, 1)],
    }
    real.createIndex()
    if previsoes:
        previsto = real.loadRes(previsoes)
    else:
        previsto = COCO()
        previsto.dataset = {**dataset, "annotations": []}
        previsto.createIndex()
    avaliador = COCOeval(real, previsto, "bbox")
    avaliador.evaluate()
    avaliador.accumulate()
    avaliador.summarize()
    metricas = dict(zip(("map", "map_50", "mar_100"), map(float, avaliador.stats[[0, 1, 8]])))
    if confianca is not None:
        tp = fp = positivos = 0
        faixa = avaliador.params.areaRng[avaliador.params.areaRngLbl.index("all")]
        iou = int(np.flatnonzero(np.isclose(avaliador.params.iouThrs, 0.50))[0])
        for imagem in avaliador.evalImgs:
            if imagem is None or imagem["aRng"] != faixa:
                continue
            entra = (np.asarray(imagem["dtScores"]) >= confianca) & ~imagem["dtIgnore"][iou]
            acerto = imagem["dtMatches"][iou] > 0
            tp += int(np.count_nonzero(entra & acerto))
            fp += int(np.count_nonzero(entra & ~acerto))
            positivos += int(np.count_nonzero(~np.asarray(imagem["gtIgnore"], dtype=bool)))
        fn = positivos - tp
        metricas.update(
            precisao_iou50=tp / (tp + fp) if tp + fp else 0.0,
            recall_iou50=tp / positivos if positivos else 0.0,
            f1_iou50=2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        )
    return metricas


@torch.inference_mode()
def avaliar(modelo, prever, pesos, arquivos, rotulos, opcoes, device, nome):
    destino = opcoes.saida / nome
    destino.mkdir(parents=True, exist_ok=True)
    amostras = destino / "amostras"
    if opcoes.amostras:
        amostras.mkdir(exist_ok=True)
    cuda = device.type == "cuda"
    parametros = sum(p.numel() for p in modelo.parameters())
    with Image.open(arquivos[0]) as origem:
        primeira = origem.convert("RGB")
    for _ in range(10):
        prever(primeira)
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    anotacoes, previsoes = [], []
    linhas = []
    for indice, arquivo in enumerate(arquivos):
        with Image.open(arquivo) as origem:
            if opcoes.cinza:
                origem = origem.convert("L")
            imagem = origem.convert("RGB")
        inicio = perf_counter()
        predicao = {k: v.cpu() for k, v in prever(imagem).items()}
        if cuda:
            torch.cuda.synchronize(device)
        tempo_ms = (perf_counter() - inicio) * 1000
        scores = predicao["scores"]
        contagem = int((scores >= opcoes.conf).sum())
        linha = {
            "imagem": arquivo.name, "arara_prevista": contagem > 0,
            "deteccoes": contagem, "maior_confianca": float(scores.max()) if len(scores) else 0.0,
            "latencia_ms": tempo_ms,
        }
        if rotulos is not None:
            alvo = ler_alvo(rotulos / f"{arquivo.stem}.txt", imagem.size)
            linha["arara_real"] = len(alvo["boxes"]) > 0
            anotacoes.extend(registros_coco(alvo, indice))
            previsoes.extend(registros_coco(predicao, indice))
        if indice < opcoes.amostras:
            salvar_imagem(imagem, predicao, opcoes.conf, amostras / arquivo.name)
        linhas.append(linha)

    tempos = [linha["latencia_ms"] for linha in linhas]
    media = float(np.mean(tempos))
    resumo = {
        "pesos": str(pesos.resolve()), "imagens": len(linhas),
        "parametros": parametros,
        "checkpoint_mib": pesos.stat().st_size / 2**20,
        "latencia_media_ms": media, "latencia_p50_ms": float(np.median(tempos)),
        "latencia_p95_ms": float(np.percentile(tempos, 95)), "fps_equivalente": 1000 / media,
        "vram_pico_tensores_mib": torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None,
    }
    if rotulos is not None:
        resumo["deteccao"] = metricas_caixas(len(linhas), anotacoes, previsoes, opcoes.conf)
        resumo["presenca"] = metricas_presenca(linhas)
    with (destino / "predicoes.csv").open("w", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=list(linhas[0]))
        escritor.writeheader()
        escritor.writerows(linhas)
    return resumo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    entrada = parser.add_mutually_exclusive_group(required=True)
    entrada.add_argument("--dataset", type=Path, help="Raiz com images/<split> e labels/<split>")
    entrada.add_argument("--entrada", type=Path, help="Imagem ou pasta de imagens sem rótulos")
    parser.add_argument("--split", default="val")
    parser.add_argument("--retina", type=Path, required=True, help="Checkpoint do RetinaNet ResNet-50")
    parser.add_argument("--arquitetura", choices=("retinanet", "fasterrcnn"), default="retinanet")
    parser.add_argument("--yolo", type=Path, help="Checkpoint YOLO opcional para avaliação no mesmo split")
    parser.add_argument("--saida", type=Path, default=ROOT / "resnet/resultados")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--conf", type=float, default=0.55)
    parser.add_argument("--cinza", action="store_true")
    parser.add_argument("--amostras", type=int, default=10, help="Quantidade de imagens anotadas por modelo")
    opcoes = parser.parse_args()
    if not CONFIANCA_AP <= opcoes.conf <= 1 or opcoes.amostras < 0:
        parser.error("conf deve estar entre 0.001 e 1 e amostras deve ser não negativo")
    device = torch.device(opcoes.device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda:0")
    rotulos = None
    if opcoes.dataset:
        rotulos = opcoes.dataset / "labels" / opcoes.split
        if not rotulos.is_dir():
            parser.error(f"Pasta de rótulos ausente: {rotulos}")
        arquivos = imagens_em(opcoes.dataset / "images" / opcoes.split)
    else:
        arquivos = imagens_em(opcoes.entrada) if opcoes.entrada.is_dir() else [opcoes.entrada]
    resumo = {
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": torch.__version__, "precisao_numerica": "FP32", "batch": 1, "imgsz": TAMANHO,
        "conf_presenca": opcoes.conf, "conf_minima_ap": CONFIANCA_AP, "iou_nms": IOU_NMS,
        "max_caixas": MAX_CAIXAS, "split": opcoes.split if rotulos else None,
        "origem": str((opcoes.dataset or opcoes.entrada).resolve()),
    }
    def carregar_escolhido(pesos, device):
        return carregar_resnet(pesos, device, opcoes.arquitetura)

    modelos = [(opcoes.arquitetura, carregar_escolhido, opcoes.retina)]
    if opcoes.yolo:
        modelos.append(("yolov8m", carregar_yolo, opcoes.yolo))
    for nome, carregar, pesos in modelos:
        print(f"Avaliando {nome} em {len(arquivos)} imagens ({device})", flush=True)
        modelo, prever = carregar(pesos, device)
        resumo[nome] = avaliar(modelo, prever, pesos, arquivos, rotulos, opcoes, device, nome)
        del modelo, prever
        if device.type == "cuda":
            torch.cuda.empty_cache()
    resultado = json.dumps(resumo, indent=2, ensure_ascii=False)
    (opcoes.saida / "comparacao.json").write_text(resultado + "\n", encoding="utf-8")
    print(resultado)


if __name__ == "__main__":
    main()
