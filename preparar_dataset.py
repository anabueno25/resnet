"""Monta treino, validação e teste estratificados em formato YOLO."""

import argparse
import csv
import hashlib
from pathlib import Path
import random
from shutil import copyfile

from baixar import DATASET
from comparar import imagens_em


def dividir(itens, rng):
    if len(itens) < 3:
        raise ValueError("Cada grupo precisa de pelo menos três imagens distintas.")
    rng.shuffle(itens)
    n_teste = max(1, int(len(itens) * 0.10))
    n_val = max(1, int(len(itens) * 0.20))
    return {"train": itens[n_val+n_teste:], "val": itens[n_teste:n_val+n_teste], "test": itens[:n_teste]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--saida", type=Path)
    parser.add_argument("--sem-negativas", action="store_true")
    args = parser.parse_args()
    destino = (args.saida or args.dataset / "final").resolve()
    if destino.exists():
        parser.error(f"O dataset de saída já existe: {destino}. Use --saida para gerar outro split.")
    rotuladas = args.dataset / "rotuladas"
    positivas = [
        (p, rotuladas / "labels" / f"{p.stem}.txt")
        for p in imagens_em(rotuladas / "images")
    ]
    if any(not r.is_file() or not r.stat().st_size for _, r in positivas):
        raise ValueError("Há imagens positivas sem caixa. Execute a autorotulagem primeiro.")
    negativas = [] if args.sem_negativas else [(p, None) for p in imagens_em(args.dataset / "negativas")]
    rng = random.Random(42)
    vistos = set()
    grupos = []
    for grupo in (positivas, negativas):
        if not grupo:
            continue
        unicas = []
        for imagem, rotulo in grupo:
            digest = hashlib.sha256(imagem.read_bytes()).hexdigest()
            if digest not in vistos:
                vistos.add(digest)
                unicas.append((imagem, rotulo))
        grupos.append(dividir(unicas, rng))
    destino.mkdir(parents=True)
    with (destino / "manifesto.csv").open("w", encoding="utf-8", newline="") as arquivo:
        escritor = csv.writer(arquivo)
        escritor.writerow(("split", "imagem", "arara_azul"))
        for split in ("train", "val", "test"):
            imagens, rotulos = destino / "images" / split, destino / "labels" / split
            imagens.mkdir(parents=True)
            rotulos.mkdir(parents=True)
            for grupo in grupos:
                for imagem, rotulo in grupo[split]:
                    copyfile(imagem, imagens / imagem.name)
                    if rotulo:
                        copyfile(rotulo, rotulos / rotulo.name)
                    escritor.writerow((split, imagem.name, int(rotulo is not None)))
            print(f"{split}: " + " + ".join(str(len(grupo[split])) for grupo in grupos))
    (destino / "data.yaml").write_text(
        'train: images/train\nval: images/val\ntest: images/test\nnames: [arara_azul]\n',
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
