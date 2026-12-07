"""Inferência para a câmera de borda e a API de avistamentos."""

from dataclasses import dataclass
from pathlib import Path
from threading import Lock

from PIL import Image
import torch

from comparar import TAMANHO, carregar_resnet, salvar_imagem
from torchvision.models.detection import RetinaNet_ResNet50_FPN_V2_Weights, retinanet_resnet50_fpn_v2


def carregar_detector_aves(device, minimo=0.05):
    pesos = RetinaNet_ResNet50_FPN_V2_Weights.DEFAULT
    bird = pesos.meta["categories"].index("bird")
    transformar = pesos.transforms()
    modelo = retinanet_resnet50_fpn_v2(
        weights=pesos, min_size=TAMANHO, max_size=TAMANHO, score_thresh=minimo,
    ).to(device).eval()

    @torch.inference_mode()
    def prever(imagem):
        saida = modelo([transformar(imagem).to(device)])[0]
        aves = saida["labels"] == bird
        return saida["boxes"][aves], saida["scores"][aves]

    return prever


@dataclass
class Resultado:
    confiancas: list[float]
    arquivo_anotado: Path


class DetectorArara:
    def __init__(self, pesos):
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        _, self.prever = carregar_resnet(pesos, device)
        self.lock = Lock()

    @torch.inference_mode()
    def detectar(self, arquivos, pasta, conf):
        pasta.mkdir(parents=True, exist_ok=True)
        resultados = []
        for arquivo in arquivos:
            with Image.open(arquivo) as origem:
                imagem = origem.convert("RGB")
            with self.lock:
                predicao = {k: v.cpu() for k, v in self.prever(imagem).items()}
            confiancas = predicao["scores"][predicao["scores"] >= conf].tolist()
            anotada = pasta / f"{arquivo.stem}.jpg"
            if confiancas:
                salvar_imagem(imagem, predicao, conf, anotada)
            resultados.append(Resultado(confiancas, anotada))
        return resultados
