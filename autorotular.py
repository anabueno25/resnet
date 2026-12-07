"""Gera caixas YOLO com a classe bird do RetinaNet genérico treinado no COCO."""

import argparse
import json
from pathlib import Path
from shutil import copyfile

from PIL import Image
import torch

from baixar import DATASET
from comparar import imagens_em
from detector import carregar_detector_aves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    imagens = imagens_em(args.dataset / "images_raw")
    destino = args.dataset / "rotuladas"
    descarte = args.dataset / "descartadas"
    for pasta in (destino / "images", destino / "labels", descarte):
        pasta.mkdir(parents=True, exist_ok=True)
    prever = carregar_detector_aves(args.device)
    contagem = {"imagens": len(imagens), "aproveitadas": 0, "descartadas": 0, "resgatadas": 0, "caixas": 0}
    with torch.inference_mode():
        for indice, arquivo in enumerate(imagens, 1):
            with Image.open(arquivo) as origem:
                imagem = origem.convert("RGB")
            largura, altura = imagem.size
            caixas, scores = prever(imagem)
            selecionadas = caixas[scores >= 0.25]
            if not len(selecionadas) and len(scores):
                selecionadas = caixas[scores.argmax().view(1)]
                contagem["resgatadas"] += 1
            rotulo = destino / "labels" / f"{arquivo.stem}.txt"
            positiva = destino / "images" / arquivo.name
            descartada = descarte / arquivo.name
            linhas = []
            for x1, y1, x2, y2 in selecionadas.cpu().tolist():
                linhas.append(
                    f"0 {(x1+x2)/(2*largura):.6f} {(y1+y2)/(2*altura):.6f} "
                    f"{(x2-x1)/largura:.6f} {(y2-y1)/altura:.6f}"
                )
            if linhas:
                copyfile(arquivo, positiva)
                rotulo.write_text("\n".join(linhas) + "\n", encoding="utf-8")
                descartada.unlink(missing_ok=True)
                contagem["aproveitadas"] += 1
                contagem["caixas"] += len(linhas)
            else:
                copyfile(arquivo, descartada)
                rotulo.unlink(missing_ok=True)
                positiva.unlink(missing_ok=True)
                contagem["descartadas"] += 1
            if indice % 100 == 0:
                print(f"{indice}/{len(imagens)} imagens processadas", flush=True)
    resumo = json.dumps(contagem, indent=2)
    (args.dataset / "autorotulagem.json").write_text(resumo + "\n", encoding="utf-8")
    print(resumo)


if __name__ == "__main__":
    main()
