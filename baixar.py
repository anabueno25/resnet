"""Baixa fotos de arara-azul e de espécies parecidas do iNaturalist."""

import argparse
import csv
from io import BytesIO
from pathlib import Path
import time

from PIL import Image
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

DATASET = Path(__file__).resolve().parent / "dataset"
API = "https://api.inaturalist.org/v1"
ALVO = "Anodorhynchus hyacinthinus"
NEGATIVAS = (
    "Ramphastos toco", "Ara ararauna", "Ara chloropterus", "Ara macao",
    "Amazona aestiva", "Eupsittula aurea", "Ramphastos tucanus",
    "Psittacara leucophthalmus",
)
CAMPOS = ("arquivo", "especie", "observacao_id", "url_foto", "licenca", "atribuicao")


def consultar(sessao, rota, **params):
    resposta = sessao.get(f"{API}/{rota}", params=params, timeout=30)
    resposta.raise_for_status()
    return resposta.json()["results"]


def baixar_especie(sessao, especie, pasta, creditos, limite, positiva):
    taxa = consultar(sessao, "taxa", q=especie, rank="species")
    taxon = next((taxon for taxon in taxa if taxon["name"] == especie), None)
    if taxon is None:
        raise ValueError(f"Espécie não encontrada no iNaturalist: {especie}")
    tid = taxon["id"]
    prefixo = "inat_" if positiva else f"neg_{tid}_"
    pasta.mkdir(parents=True, exist_ok=True)
    existentes = set()
    if creditos.exists():
        with creditos.open(encoding="utf-8", newline="") as arquivo:
            existentes = {
                linha["arquivo"] for linha in csv.DictReader(arquivo)
                if linha["especie"] == especie and (pasta / linha["arquivo"]).is_file()
            }
    print(f"{especie}: {len(existentes)} de até {limite}", flush=True)
    if len(existentes) >= limite:
        return
    novo = not creditos.exists()
    with creditos.open("a", encoding="utf-8", newline="") as arquivo:
        escritor = csv.DictWriter(arquivo, fieldnames=CAMPOS)
        if novo:
            escritor.writeheader()
        pagina = 1
        while len(existentes) < limite:
            observacoes = consultar(
                sessao, "observations", taxon_id=tid, photos="true", quality_grade="research",
                per_page=100, page=pagina, order_by="votes",
            )
            if not observacoes:
                break
            for obs in observacoes:
                nome = f"{prefixo}{obs['id']}.jpg"
                fotos = obs.get("photos") or []
                if nome in existentes or not fotos or not fotos[0].get("url"):
                    continue
                foto = fotos[0]
                url = foto["url"].replace("/square.", "/medium.")
                try:
                    resposta = sessao.get(url, timeout=20)
                    resposta.raise_for_status()
                    with Image.open(BytesIO(resposta.content)) as origem:
                        imagem = origem.convert("RGB")
                except (requests.RequestException, OSError) as erro:
                    print(f"Foto {obs['id']} indisponível: {erro}", flush=True)
                    continue
                temporario = pasta / f"{nome}.tmp"
                imagem.save(temporario, format="JPEG", quality=95)
                temporario.replace(pasta / nome)
                escritor.writerow(dict(zip(CAMPOS, (
                    nome, especie, obs["id"], url, foto.get("license_code") or "",
                    foto.get("attribution") or "",
                ))))
                arquivo.flush()
                existentes.add(nome)
                if len(existentes) % 25 == 0:
                    print(f"  {len(existentes)}/{limite}", flush=True)
                time.sleep(0.4)
                if len(existentes) >= limite:
                    break
            pagina += 1
    if not existentes:
        raise RuntimeError(f"Nenhuma foto obtida para {especie}")
    print(f"{especie}: {len(existentes)} fotos disponíveis", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--tipo", choices=("positivas", "negativas", "todas"), default="todas")
    parser.add_argument("--positivas", type=int, default=2000)
    parser.add_argument("--por-especie", type=int, default=80)
    opcoes = parser.parse_args()
    if min(opcoes.positivas, opcoes.por_especie) < 1:
        parser.error("As quantidades devem ser positivas")
    opcoes.dataset.mkdir(parents=True, exist_ok=True)
    with requests.Session() as sessao:
        sessao.headers["User-Agent"] = "TCC-arara-azul-resnet/1.0 (pesquisa academica)"
        retry = Retry(total=3, backoff_factor=1, status_forcelist=(429, 500, 502, 503, 504))
        sessao.mount("https://", HTTPAdapter(max_retries=retry))
        if opcoes.tipo != "negativas":
            baixar_especie(sessao, ALVO, opcoes.dataset / "images_raw",
                           opcoes.dataset / "creditos_positivas.csv", opcoes.positivas, True)
        if opcoes.tipo != "positivas":
            for especie in NEGATIVAS:
                baixar_especie(sessao, especie, opcoes.dataset / "negativas",
                               opcoes.dataset / "creditos_negativas.csv", opcoes.por_especie, False)


if __name__ == "__main__":
    main()
