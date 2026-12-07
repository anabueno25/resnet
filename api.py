"""API de detec??o e avistamentos com RetinaNet-ResNet50-FPN v2."""

from __future__ import annotations

import json
import os
import re
import tempfile
import uuid
from contextlib import asynccontextmanager
from datetime import date, datetime, timezone
from pathlib import Path
from urllib.parse import quote

import boto3
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from detector import DetectorArara

# ------------------------------------------------------------------
CONF = 0.55        # confianca minima. Abaixo disto, consideramos "nao e arara".
S3_BUCKET_NAME = os.environ.get("RESNET_S3_BUCKET", "")
S3_TRUSTED_BUCKET_NAME = os.environ.get("RESNET_S3_TRUSTED_BUCKET", "")
EXTENSOES_VALIDAS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
ORIGENS_PERMITIDAS = ["http://localhost:4200"]
# /avistamento
MAX_FRAMES_AVISTAMENTO = 30   # limite de imagens por requisicao (a borda envia 10-20)
MIN_FRAMES_ARARA = 2          # frames com deteccao para o avistamento contar como arara
PREFIXO_AVISTAMENTOS = "avistamentos"
CAMERA_DETECTAR = "populacao"
# ------------------------------------------------------------------

modelo: DetectorArara | None = None
s3_client = None
_ID_VALIDO = re.compile(r"^[A-Za-z0-9_-]{1,64}$")   # camera_id e id_avistamento (seguro p/ chave S3)


class ResultadoDeteccao(BaseModel):
    arara_presente: bool
    url_s3: str


class ResultadoFrame(BaseModel):
    indice: int
    arquivo_enviado: str
    arara_presente: bool
    confiancas: list[float]
    url_s3: str


class ResultadoAvistamento(BaseModel):
    id_avistamento: str
    arara_presente: bool
    frames_total: int
    frames_com_arara: int
    conf_maxima: float
    url_resultado: str
    frames: list[ResultadoFrame]


class ResultadoListagemCameras(BaseModel):
    cameras: list[str]


class DataComAvistamentos(BaseModel):
    data: str
    avistamentos: list[str]


class ResultadoListagemDatas(BaseModel):
    datas: list[DataComAvistamentos]


class ResultadoListagemImagens(BaseModel):
    urls: list[str]


def montar_url_publica(key: str) -> str:
    regiao = s3_client.meta.region_name or "us-east-1"
    return f"https://{S3_BUCKET_NAME}.s3.{regiao}.amazonaws.com/{quote(key, safe='/')}"


@asynccontextmanager
async def lifespan(app: FastAPI):
    global modelo, s3_client
    if not S3_BUCKET_NAME or not S3_TRUSTED_BUCKET_NAME:
        raise RuntimeError("Defina RESNET_S3_BUCKET e RESNET_S3_TRUSTED_BUCKET.")
    padrao = Path(__file__).resolve().parent / "runs/retinanet/best.pt"
    pesos = Path(os.environ.get("RESNET_PESOS", padrao))
    modelo = DetectorArara(pesos)
    s3_client = boto3.client("s3")
    yield


app = FastAPI(title="Detector de Arara-Azul", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=ORIGENS_PERMITIDAS,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.post("/detectar", response_model=ResultadoDeteccao)
def detectar(imagem: UploadFile = File(...)) -> ResultadoDeteccao:
    nome_arquivo = re.split(r"[\\/]", imagem.filename or "")[-1]
    sufixo = Path(nome_arquivo).suffix.lower()
    if sufixo not in EXTENSOES_VALIDAS:
        raise HTTPException(status_code=400, detail=f"Extensao nao suportada: {sufixo or '(nenhuma)'}")

    request_id = uuid.uuid4().hex
    prefixo = f"{PREFIXO_AVISTAMENTOS}/{CAMERA_DETECTAR}/{datetime.now(timezone.utc):%Y-%m-%d}/{request_id}"
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        entrada = tmp_dir / f"{request_id}{sufixo}"
        with entrada.open("wb") as f:
            f.write(imagem.file.read())

        s3_key_original = f"{prefixo}/{nome_arquivo}"
        try:
            s3_client.upload_file(str(entrada), S3_TRUSTED_BUCKET_NAME, s3_key_original)
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Falha ao enviar imagem original para o S3: {exc}") from exc

        resultados = modelo.detectar([entrada], tmp_dir / "saida", CONF)
        if not resultados:
            raise HTTPException(status_code=500, detail="Falha ao processar a imagem.")

        r = resultados[0]
        arara_presente = bool(r.confiancas)

        url_s3 = ""
        if arara_presente:
            arquivo_saida = r.arquivo_anotado
            if not arquivo_saida.exists():
                raise HTTPException(status_code=500, detail="Imagem processada nao encontrada apos a deteccao.")

            s3_key = f"{prefixo}/{nome_arquivo}"
            try:
                s3_client.upload_file(
                    str(arquivo_saida),
                    S3_BUCKET_NAME,
                    s3_key,
                    ExtraArgs={"ContentType": "image/jpeg"},
                )
            except Exception as exc:
                raise HTTPException(status_code=502, detail=f"Falha ao enviar imagem para o S3: {exc}") from exc
            url_s3 = montar_url_publica(s3_key)
        else:
            try:
                s3_client.put_object(Bucket=S3_BUCKET_NAME, Key=f"{prefixo}/", Body=b"")
            except Exception as exc:
                raise HTTPException(
                    status_code=502,
                    detail=f"Falha ao criar a pasta vazia do avistamento no S3: {exc}",
                ) from exc

    return ResultadoDeteccao(arara_presente=arara_presente, url_s3=url_s3)


@app.get("/listagem-cameras", response_model=ResultadoListagemCameras)
def listagem_cameras() -> ResultadoListagemCameras:
    prefixo = f"{PREFIXO_AVISTAMENTOS}/"
    try:
        paginador = s3_client.get_paginator("list_objects_v2")
        paginas = paginador.paginate(
            Bucket=S3_BUCKET_NAME,
            Prefix=prefixo,
            Delimiter="/",
        )
        cameras = {
            item["Prefix"][len(prefixo):].rstrip("/")
            for pagina in paginas
            for item in pagina.get("CommonPrefixes", [])
            if item.get("Prefix", "").startswith(prefixo)
            and item["Prefix"][len(prefixo):].rstrip("/")
        }
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Falha ao listar câmeras no S3: {exc}") from exc

    return ResultadoListagemCameras(cameras=sorted(cameras))


@app.get("/listagem-datas/{camera_id}", response_model=ResultadoListagemDatas)
def listagem_datas(camera_id: str) -> ResultadoListagemDatas:
    if not _ID_VALIDO.fullmatch(camera_id):
        raise HTTPException(
            status_code=400,
            detail="camera_id invalido: use so letras, numeros, '-' e '_' (ate 64).",
        )

    prefixo = f"{PREFIXO_AVISTAMENTOS}/{camera_id}/"
    try:
        paginador = s3_client.get_paginator("list_objects_v2")
        paginas_datas = paginador.paginate(
            Bucket=S3_BUCKET_NAME,
            Prefix=prefixo,
            Delimiter="/",
        )
        datas_com_avistamentos = []
        for pagina in paginas_datas:
            for item in pagina.get("CommonPrefixes", []):
                prefixo_data = item.get("Prefix", "")
                if not prefixo_data.startswith(prefixo):
                    continue
                nome_data = prefixo_data[len(prefixo):].rstrip("/")
                if not _eh_data_iso(nome_data):
                    continue

                paginas_avistamentos = paginador.paginate(
                    Bucket=S3_BUCKET_NAME,
                    Prefix=prefixo_data,
                    Delimiter="/",
                )
                avistamentos = set()
                for pagina_avistamentos in paginas_avistamentos:
                    for item_avistamento in pagina_avistamentos.get("CommonPrefixes", []):
                        prefixo_avistamento = item_avistamento.get("Prefix", "")
                        if prefixo_avistamento.startswith(prefixo_data):
                            id_avistamento = prefixo_avistamento[len(prefixo_data):].rstrip("/")
                            if id_avistamento:
                                avistamentos.add(id_avistamento)
                datas_com_avistamentos.append({
                    "data": nome_data,
                    "avistamentos": sorted(avistamentos),
                })
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Falha ao listar datas e avistamentos da câmera no S3: {exc}",
        ) from exc

    return ResultadoListagemDatas(
        datas=sorted(datas_com_avistamentos, key=lambda item: item["data"]),
    )


def _eh_data_iso(valor: str) -> bool:
    try:
        return date.fromisoformat(valor).isoformat() == valor
    except ValueError:
        return False


@app.get(
    "/listagem-imagens/{camera_id}/{data}/{id_avistamento}",
    response_model=ResultadoListagemImagens,
)
def listagem_imagens(
    camera_id: str,
    data: str,
    id_avistamento: str,
) -> ResultadoListagemImagens:
    if not _ID_VALIDO.fullmatch(camera_id):
        raise HTTPException(
            status_code=400,
            detail="camera_id invalido: use so letras, numeros, '-' e '_' (ate 64).",
        )
    if not _ID_VALIDO.fullmatch(id_avistamento):
        raise HTTPException(
            status_code=400,
            detail="id_avistamento invalido: use so letras, numeros, '-' e '_' (ate 64).",
        )
    if not _eh_data_iso(data):
        raise HTTPException(status_code=400, detail="data invalida: use o formato YYYY-MM-DD.")

    prefixo = f"{PREFIXO_AVISTAMENTOS}/{camera_id}/{data}/{id_avistamento}/"
    try:
        paginador = s3_client.get_paginator("list_objects_v2")
        paginas = paginador.paginate(Bucket=S3_BUCKET_NAME, Prefix=prefixo)
        chaves_imagens = {
            objeto["Key"]
            for pagina in paginas
            for objeto in pagina.get("Contents", [])
            if objeto.get("Key", "").startswith(prefixo)
            and Path(objeto["Key"]).suffix.lower() in EXTENSOES_VALIDAS
        }
    except Exception as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Falha ao listar imagens da câmera no S3: {exc}",
        ) from exc

    return ResultadoListagemImagens(urls=[
        montar_url_publica(chave) for chave in sorted(chaves_imagens)
    ])


def _enviar_json(bucket: str, key: str, dados) -> None:
    s3_client.put_object(Bucket=bucket, Key=key, ContentType="application/json",
                         Body=json.dumps(dados, ensure_ascii=False, indent=2).encode("utf-8"))


def _data_do_avistamento(metadados) -> datetime | None:
    """Data/hora (UTC) do campo "inicio" do metadata da borda, se existir e for valido."""
    if not isinstance(metadados, dict) or not isinstance(metadados.get("inicio"), str):
        return None
    try:
        inicio = datetime.fromisoformat(metadados["inicio"])
    except ValueError:
        return None
    if inicio.tzinfo is None:
        inicio = inicio.replace(tzinfo=timezone.utc)
    return inicio.astimezone(timezone.utc)


@app.post("/avistamento", response_model=ResultadoAvistamento)
def avistamento(
    imagens: list[UploadFile] = File(...),
    camera_id: str = Form("cam01"),
    id_avistamento: str | None = Form(None),
    metadata: str | None = Form(None),
) -> ResultadoAvistamento:
    # ---- validacoes (antes de gravar qualquer coisa no S3) ----
    if not imagens:
        raise HTTPException(status_code=400, detail="Envie pelo menos uma imagem no campo 'imagens'.")
    if len(imagens) > MAX_FRAMES_AVISTAMENTO:
        raise HTTPException(status_code=400,
                            detail=f"Maximo de {MAX_FRAMES_AVISTAMENTO} imagens por avistamento "
                                   f"(recebidas: {len(imagens)}).")
    if not _ID_VALIDO.match(camera_id):
        raise HTTPException(status_code=400,
                            detail="camera_id invalido: use so letras, numeros, '-' e '_' (ate 64).")
    if id_avistamento is not None and not _ID_VALIDO.match(id_avistamento):
        raise HTTPException(status_code=400,
                            detail="id_avistamento invalido: use so letras, numeros, '-' e '_' (ate 64).")
    sufixos = [Path(img.filename or "").suffix.lower() for img in imagens]
    invalidas = [img.filename or "(sem nome)" for img, suf in zip(imagens, sufixos)
                 if suf not in EXTENSOES_VALIDAS]
    if invalidas:
        raise HTTPException(status_code=400, detail=f"Extensao nao suportada em: {', '.join(invalidas)}")
    metadados_borda = None
    if metadata:
        try:
            metadados_borda = json.loads(metadata)
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail=f"metadata nao e um JSON valido: {exc}") from exc

    id_avistamento = id_avistamento or uuid.uuid4().hex
    recebido_em = datetime.now(timezone.utc)
    # a data da pasta e a do AVISTAMENTO: um reenvio atrasado (fila da borda) cai na
    # mesma pasta do envio original, mesmo que seja reenviado em outro dia
    data_pasta = _data_do_avistamento(metadados_borda) or recebido_em
    prefixo = f"{PREFIXO_AVISTAMENTOS}/{camera_id}/{data_pasta:%Y-%m-%d}/{id_avistamento}"

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)

        # ---- salva os frames com nomes padronizados e sobe os originais (trusted) ----
        entradas: list[Path] = []
        for i, (img, suf) in enumerate(zip(imagens, sufixos), 1):
            entrada = tmp_dir / f"frame_{i:03d}{suf}"
            entrada.write_bytes(img.file.read())
            entradas.append(entrada)
        try:
            for entrada in entradas:
                s3_client.upload_file(str(entrada), S3_TRUSTED_BUCKET_NAME, f"{prefixo}/{entrada.name}")
            if metadados_borda is not None:
                _enviar_json(S3_TRUSTED_BUCKET_NAME, f"{prefixo}/metadata.json", metadados_borda)
        except Exception as exc:
            raise HTTPException(status_code=502,
                                detail=f"Falha ao enviar os frames originais para o S3: {exc}") from exc

        # ---- deteccao com o modelo especializado (todos os frames de uma vez) ----
        resultados = modelo.detectar(entradas, tmp_dir / "saida", CONF)
        if len(resultados) != len(entradas):
            raise HTTPException(status_code=500, detail="Falha ao processar as imagens do avistamento.")

        # ---- sobe somente frames com deteccao (client) e monta o resultado ----
        frames: list[ResultadoFrame] = []
        try:
            for i, (img, entrada, r) in enumerate(zip(imagens, entradas, resultados), 1):
                confs = sorted((round(float(c), 4) for c in r.confiancas), reverse=True)
                url_s3 = ""
                if confs:
                    arquivo_saida = r.arquivo_anotado
                    if not arquivo_saida.exists():
                        raise HTTPException(status_code=500,
                                            detail=f"Imagem processada nao encontrada: {arquivo_saida.name}")
                    key = f"{prefixo}/{entrada.stem}_det.jpg"
                    s3_client.upload_file(str(arquivo_saida), S3_BUCKET_NAME, key)
                    url_s3 = montar_url_publica(key)
                frames.append(ResultadoFrame(
                    indice=i, arquivo_enviado=img.filename or entrada.name,
                    arara_presente=bool(confs), confiancas=confs, url_s3=url_s3,
                ))
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502,
                                detail=f"Falha ao enviar os frames processados para o S3: {exc}") from exc

    # ---- decisao pelo avistamento inteiro ----
    frames_com_arara = sum(f.arara_presente for f in frames)
    minimo = min(MIN_FRAMES_ARARA, len(frames))   # com 1 frame so, vale a deteccao dele
    conf_maxima = max((f.confiancas[0] for f in frames if f.confiancas), default=0.0)

    key_resultado = f"{prefixo}/resultado.json"
    resultado = ResultadoAvistamento(
        id_avistamento=id_avistamento,
        arara_presente=frames_com_arara >= minimo,
        frames_total=len(frames),
        frames_com_arara=frames_com_arara,
        conf_maxima=conf_maxima,
        url_resultado=montar_url_publica(key_resultado),
        frames=frames,
    )
    try:
        _enviar_json(S3_BUCKET_NAME, key_resultado, {
            **resultado.model_dump(),
            "camera_id": camera_id,
            "recebido_em": recebido_em.isoformat(),
            "regra": {"conf": CONF, "iou": 0.30, "min_frames_arara": minimo},
            "metadata_borda": metadados_borda,
        })
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Falha ao enviar resultado.json para o S3: {exc}") from exc

    return resultado
