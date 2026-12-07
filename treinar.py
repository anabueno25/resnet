"""Treina RetinaNet com backbone ResNet-50 no dataset de detecção do YOLO."""

import argparse
import csv
from functools import partial
import json
from pathlib import Path
from time import perf_counter

from PIL import Image
import torch
from comparar import (
    ROOT, TAMANHO, CONFIANCA_AP, IOU_NMS, imagens_em, ler_alvo,
    metricas_caixas, registros_coco,
)
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_V2_Weights, RetinaNet_ResNet50_FPN_V2_Weights,
    fasterrcnn_resnet50_fpn_v2, retinanet_resnet50_fpn_v2,
)
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.retinanet import RetinaNetClassificationHead
from torchvision.transforms.functional import to_tensor
from baixar import DATASET


class DatasetAraras(Dataset):
    def __init__(self, raiz, split, cinza):
        self.imagens = imagens_em(raiz / "images" / split)
        self.rotulos = raiz / "labels" / split
        self.cinza = cinza
        self.augment = split == "train"
        if not self.rotulos.is_dir():
            raise ValueError(f"Pasta de rótulos ausente: {self.rotulos}")

    def __len__(self):
        return len(self.imagens)

    def __getitem__(self, indice):
        caminho = self.imagens[indice]
        with Image.open(caminho) as origem:
            if self.cinza:
                origem = origem.convert("L")
            imagem = origem.convert("RGB").resize((TAMANHO, TAMANHO))
        alvo = ler_alvo(self.rotulos / f"{caminho.stem}.txt", imagem.size)
        alvo["labels"] += 1
        if self.augment and torch.rand(()) < 0.5:
            imagem = imagem.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            caixas = alvo["boxes"]
            caixas[:, [0, 2]] = imagem.width - caixas[:, [2, 0]]
        return to_tensor(imagem), alvo


def agrupar(batch):
    return tuple(zip(*batch))


def criar_modelo(arquitetura, sem_pre_treino):
    opcoes = dict(weights_backbone=None, min_size=TAMANHO, max_size=TAMANHO)
    if arquitetura == "fasterrcnn":
        pesos = None if sem_pre_treino else FasterRCNN_ResNet50_FPN_V2_Weights.DEFAULT
        modelo = fasterrcnn_resnet50_fpn_v2(
            **opcoes, weights=pesos, box_score_thresh=CONFIANCA_AP, box_nms_thresh=IOU_NMS,
        )
        entrada = modelo.roi_heads.box_predictor.cls_score.in_features
        modelo.roi_heads.box_predictor = FastRCNNPredictor(entrada, 2)
        return modelo
    pesos = None if sem_pre_treino else RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
    modelo = retinanet_resnet50_fpn_v2(
        **opcoes, weights=pesos, score_thresh=CONFIANCA_AP, nms_thresh=IOU_NMS,
    )
    modelo.head.classification_head = RetinaNetClassificationHead(
        in_channels=256, num_anchors=modelo.head.classification_head.num_anchors,
        num_classes=2, norm_layer=partial(torch.nn.GroupNorm, 32),
    )
    return modelo


@torch.inference_mode()
def validar(modelo, loader, device):
    modelo.eval()
    anotacoes, previsoes = [], []
    for indice, (imagens, alvos) in enumerate(loader):
        predicao = modelo([imagens[0].to(device)])[0]
        arara = predicao["labels"] == 1
        predicao = {k: v[arara].cpu() for k, v in predicao.items()}
        anotacoes.extend(registros_coco(alvos[0], indice))
        previsoes.extend(registros_coco(predicao, indice))
    return metricas_caixas(len(loader.dataset), anotacoes, previsoes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default=DATASET / "final", type=Path)
    parser.add_argument("--saida", type=Path)
    parser.add_argument("--arquitetura", choices=("retinanet", "fasterrcnn"), default="retinanet")
    parser.add_argument("--epocas", default=60, type=int)
    parser.add_argument("--batch", default=2, type=int)
    parser.add_argument("--patience", type=int, help="Para após este número de épocas sem melhora")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--cinza", action="store_true", help="Treina e valida em escala de cinza")
    parser.add_argument("--fp32", action="store_true", help="Desativa precisão mista no treino CUDA")
    parser.add_argument("--sem-pre-treino", action="store_true", help="Começa com pesos aleatórios")
    opcoes = parser.parse_args()
    if opcoes.saida is None:
        sufixo = "_cinza" if opcoes.cinza else ""
        opcoes.saida = ROOT / "resnet/runs" / (opcoes.arquitetura + sufixo)
    if min(opcoes.epocas, opcoes.batch) < 1 or (opcoes.patience is not None and opcoes.patience < 1):
        parser.error("epocas, batch e patience devem ser positivos")
    device = torch.device(opcoes.device)
    cuda = device.type == "cuda"
    amp = cuda and not opcoes.fp32
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    torch.manual_seed(42)
    treino = DataLoader(DatasetAraras(opcoes.dataset, "train", opcoes.cinza), batch_size=opcoes.batch,
                        shuffle=True, collate_fn=agrupar)
    val = DataLoader(DatasetAraras(opcoes.dataset, "val", opcoes.cinza), batch_size=1, collate_fn=agrupar)
    print(f"Treino: {len(treino.dataset)} | Validação: {len(val.dataset)} | "
          f"{device} | {'AMP' if amp else 'FP32'}", flush=True)
    modelo = criar_modelo(opcoes.arquitetura, opcoes.sem_pre_treino).to(device)
    otimizador = torch.optim.SGD(
        (p for p in modelo.parameters() if p.requires_grad),
        lr=0.0005, momentum=0.9, weight_decay=0.0001,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(otimizador, T_max=opcoes.epocas)
    opcoes.saida.mkdir(parents=True, exist_ok=True)
    melhor_ap = -float("inf")
    melhor_epoca = 0
    tempo_treino_total = 0.0
    tempo_validacao_total = 0.0
    pico_vram = 0.0 if cuda else None
    inicio_execucao = perf_counter()
    with (opcoes.saida / "epocas.csv").open("x", newline="", encoding="utf-8") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=[
            "epoca", "perda", "treino_s", "validacao_s", "vram_treino_mib", "map", "map_50", "mar_100",
        ])
        escritor.writeheader()
        for epoca in range(1, opcoes.epocas + 1):
            modelo.train()
            if cuda:
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            inicio = perf_counter()
            perda_total = 0.0
            for imagens, alvos in treino:
                imagens = [imagem.to(device) for imagem in imagens]
                alvos = [{k: v.to(device) for k, v in alvo.items()} for alvo in alvos]
                otimizador.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, enabled=amp):
                    perda = sum(modelo(imagens, alvos).values())
                scaler.scale(perda).backward()
                scaler.step(otimizador)
                scaler.update()
                perda_total += perda.detach().item()
            scheduler.step()
            treino_s = perf_counter() - inicio
            vram = torch.cuda.max_memory_allocated(device) / 2**20 if cuda else None
            inicio_val = perf_counter()
            metricas = validar(modelo, val, device)
            linha = {
                "epoca": epoca, "perda": perda_total / len(treino), "treino_s": treino_s,
                "validacao_s": perf_counter() - inicio_val, "vram_treino_mib": vram, **metricas,
            }
            if metricas["map"] > melhor_ap:
                melhor_ap = metricas["map"]
                melhor_epoca = epoca
                torch.save(modelo.state_dict(), opcoes.saida / "best.tmp")
                (opcoes.saida / "best.tmp").replace(opcoes.saida / "best.pt")
            torch.save(modelo.state_dict(), opcoes.saida / "last.tmp")
            (opcoes.saida / "last.tmp").replace(opcoes.saida / "last.pt")
            escritor.writerow(linha)
            arquivo.flush()
            tempo_treino_total += linha["treino_s"]
            tempo_validacao_total += linha["validacao_s"]
            if cuda:
                pico_vram = max(pico_vram, vram)
            print(linha, flush=True)
            if opcoes.patience is not None and epoca - melhor_epoca >= opcoes.patience:
                print(f"Treino interrompido sem melhora desde a época {melhor_epoca}.")
                break
    resumo = {
        "arquitetura": opcoes.arquitetura, "imagens_treino": len(treino.dataset),
        "imagens_validacao": len(val.dataset), "batch": opcoes.batch,
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if cuda else None,
        "amp": amp, "cinza": opcoes.cinza, "epocas_executadas": epoca,
        "melhor_epoca": melhor_epoca, "melhor_map_validacao": melhor_ap,
        "treino_total_s": tempo_treino_total, "validacao_total_s": tempo_validacao_total,
        "tempo_execucao_s": perf_counter() - inicio_execucao, "vram_treino_pico_mib": pico_vram,
    }
    (opcoes.saida / "treinamento.json").write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False) + "\n", encoding="utf-8",
    )


if __name__ == "__main__":
    main()
