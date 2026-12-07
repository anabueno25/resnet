"""Agrupa frames da c?mera em avistamentos com RetinaNet COCO."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import threading
import time
import uuid
from contextlib import ExitStack
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import requests
import torch
from PIL import Image
from detector import carregar_detector_aves

# ------------------------------------------------------------------
MODELO = "retinanet_resnet50_fpn_v2_coco"
FONTE = os.environ.get("RESNET_CAMERA", "0")
CAMERA = int(FONTE) if FONTE.isdecimal() else FONTE              # 0 = webcam do notebook. Tambem aceita "video.mp4" ou "rtsp://..."
CAMERA_ID = "cam01"     # identifica a camera no S3 (letras, numeros, "-" e "_")
ANALISAR_A_CADA = 5     # roda o RetinaNet 1 vez a cada 5 frames lidos
CONF = 0.25             # baixo de proposito: na borda e melhor sobrar do que perder ave
IMGSZ = 640
JANELA = "Camera de borda - deteccao de passaros (q para sair)"

# avistamentos
K_ANALISES_INICIO = 3           # analises seguidas com passaro para abrir um avistamento
SEGUNDOS_SEM_PASSARO = 5.0      # X: tempo sem passaro para fechar o avistamento
DURACAO_MAXIMA_S = 60.0         # avistamentos mais longos sao divididos em partes
MAX_FRAMES_POR_AVISTAMENTO = 15 # frames enviados por avistamento (api.py aceita ate 30)
PASTA_AVISTAMENTOS = Path(__file__).resolve().parent / "avistamentos"

# envio para a nuvem
API_URL = os.environ.get("RESNET_API_URL")
INTERVALO_RETENTATIVA_S = 30    # de quanto em quanto tempo tenta reenviar os pendentes
TIMEOUT_ENVIO_S = 120
# ------------------------------------------------------------------

EM_ANDAMENTO = PASTA_AVISTAMENTOS / "_em_andamento"
PENDENTES = PASTA_AVISTAMENTOS / "pendentes"
ENVIADOS = PASTA_AVISTAMENTOS / "enviados"
REJEITADOS = PASTA_AVISTAMENTOS / "rejeitados"

OCIOSO, ATIVO, ENCERRANDO = "OCIOSO", "ATIVO", "ENCERRANDO"


def abrir_camera(fonte):
    # no Windows, CAP_DSHOW abre a webcam bem mais rapido que o backend padrao
    if isinstance(fonte, int):
        cap = cv2.VideoCapture(fonte, cv2.CAP_DSHOW)
        if cap.isOpened():
            return cap
    return cv2.VideoCapture(fonte)


def criar_relogio(cap, fonte):
    """Relogio em segundos usado pela maquina de estados.
    Arquivo de video: usa o tempo DO VIDEO (o arquivo e lido mais rapido que o tempo
    real, entao o relogio de parede deixaria os avistamentos curtos demais).
    Webcam / stream: usa o relogio do computador."""
    eh_arquivo = isinstance(fonte, str) and not fonte.lower().startswith(("rtsp://", "http://", "https://"))
    if eh_arquivo:
        return lambda: cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
    t0 = time.perf_counter()
    return lambda: time.perf_counter() - t0


def agora_iso(dt: datetime | None = None) -> str:
    return (dt or datetime.now()).astimezone().isoformat(timespec="seconds")


def mover_pasta(pasta: Path, destino: Path) -> Path:
    destino.mkdir(parents=True, exist_ok=True)
    return pasta.replace(destino / pasta.name)


# ------------------------------------------------------------------
# Avistamento
# ------------------------------------------------------------------
@dataclass
class Avistamento:
    id: str
    visita_id: str
    parte: int
    t_inicio: float            # relogio da fonte
    inicio: str                # data/hora ISO
    t_ultimo_passaro: float
    pasta: Path
    frames: list[tuple[float, float, Path]] = field(default_factory=list)  # (t, conf, arquivo)
    analises_com_passaro: int = 0

    @classmethod
    def abrir(cls, t_inicio: float, t_atual: float, visita_id: str | None = None, parte: int = 1):
        agora = datetime.now()
        id_ = f"{agora:%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
        pasta = EM_ANDAMENTO / id_
        pasta.mkdir(parents=True, exist_ok=True)
        inicio = agora - timedelta(seconds=max(t_atual - t_inicio, 0.0))
        return cls(id_, visita_id or id_, parte, t_inicio, agora_iso(inicio), t_inicio, pasta)

    def registrar(self, t: float, conf: float, frame) -> None:
        """Grava o frame ORIGINAL (sem caixas) em disco e guarda so o caminho."""
        arquivo = self.pasta / f"c_{len(self.frames):05d}.jpg"
        cv2.imwrite(str(arquivo), frame, [cv2.IMWRITE_JPEG_QUALITY, 90])
        self.frames.append((t, conf, arquivo))
        self.t_ultimo_passaro = t
        self.analises_com_passaro += 1


def selecionar_frames(frames, n):
    """Ate n frames: divide o avistamento em n trechos de tempo iguais e pega o frame
    de MAIOR confianca de cada trecho (cobre comeco, meio e fim sem amontoar frames
    quase iguais quando a confianca empata). Trechos vazios (ave escondida) sao
    completados com os frames de maior confianca que sobraram. Ordem cronologica."""
    if len(frames) <= n:
        return list(frames)
    t0, t1 = frames[0][0], frames[-1][0]
    largura = (t1 - t0) / n or 1.0
    melhor_por_trecho: dict[int, tuple[float, float, Path]] = {}
    for f in frames:
        trecho = min(int((f[0] - t0) / largura), n - 1)
        if trecho not in melhor_por_trecho or f[1] > melhor_por_trecho[trecho][1]:
            melhor_por_trecho[trecho] = f
    escolhidos = list(melhor_por_trecho.values())
    if len(escolhidos) < n:
        usados = {f[2] for f in escolhidos}
        sobra = sorted((f for f in frames if f[2] not in usados), key=lambda f: f[1], reverse=True)
        escolhidos += sobra[:n - len(escolhidos)]
    return sorted(escolhidos, key=lambda f: f[0])


def fechar_avistamento(av: Avistamento, motivo: str) -> int:
    """Seleciona os frames, grava o metadata.json e move a pasta para pendentes/.
    Devolve quantos frames ficaram para envio (0 = avistamento descartado)."""
    if not av.frames:
        shutil.rmtree(av.pasta, ignore_errors=True)
        return 0

    selecionados = selecionar_frames(av.frames, MAX_FRAMES_POR_AVISTAMENTO)
    manter = {f[2] for f in selecionados}
    for _, _, arquivo in av.frames:
        if arquivo not in manter:
            arquivo.unlink(missing_ok=True)

    info_frames = []
    for i, (t, conf, arquivo) in enumerate(selecionados, 1):
        novo = arquivo.with_name(f"frame_{i:03d}.jpg")
        arquivo.rename(novo)
        info_frames.append({"arquivo": novo.name,
                            "t_desde_inicio_s": round(t - av.t_inicio, 2),
                            "conf_borda": round(conf, 4)})

    metadata = {
        "id_borda": av.id,
        "visita_id": av.visita_id,
        "parte": av.parte,
        "camera_id": CAMERA_ID,
        "inicio": av.inicio,
        "fechado_em": agora_iso(),
        "duracao_s": round(av.t_ultimo_passaro - av.t_inicio, 2),  # 1a ate ultima deteccao
        "motivo_fim": motivo,
        "analises_com_passaro": av.analises_com_passaro,
        "frames_enviados": info_frames,
        "config_borda": {
            "modelo": MODELO, "conf": CONF, "imgsz": IMGSZ,
            "analisar_a_cada": ANALISAR_A_CADA,
            "k_analises_inicio": K_ANALISES_INICIO,
            "segundos_sem_passaro": SEGUNDOS_SEM_PASSARO,
            "duracao_maxima_s": DURACAO_MAXIMA_S,
        },
    }
    (av.pasta / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
    # a pasta so aparece em pendentes/ quando esta completa (o envio nunca pega pela metade)
    mover_pasta(av.pasta, PENDENTES)
    print(f"[{time.strftime('%H:%M:%S')}] avistamento {av.id} FECHADO ({motivo}): "
          f"{metadata['duracao_s']:.1f}s, {av.analises_com_passaro} analises com passaro, "
          f"{len(info_frames)} frames salvos em {PENDENTES / av.id}")
    return len(info_frames)


# ------------------------------------------------------------------
# Envio para a API (thread separada, para nao travar a camera)
# ------------------------------------------------------------------
def enviar_avistamento(pasta: Path) -> bool:
    """Envia uma pasta de pendentes/. True = pode seguir para a proxima;
    False = API fora do ar / erro do servidor (tenta tudo de novo depois)."""
    metadata = (pasta / "metadata.json").read_text(encoding="utf-8")
    frames = sorted(pasta.glob("frame_*.jpg"))
    try:
        with ExitStack() as pilha:
            arquivos = [("imagens", (p.name, pilha.enter_context(p.open("rb")), "image/jpeg"))
                        for p in frames]
            # o nome da pasta e o id do avistamento; a API usa como nome da pasta no S3,
            # entao um reenvio sobrescreve o mesmo avistamento em vez de duplicar
            resp = requests.post(API_URL, files=arquivos, timeout=TIMEOUT_ENVIO_S,
                                 data={"camera_id": CAMERA_ID, "id_avistamento": pasta.name,
                                       "metadata": metadata})
    except requests.RequestException as exc:
        print(f"  [envio] {pasta.name}: sem conexao com a API ({exc.__class__.__name__}); "
              f"nova tentativa em {INTERVALO_RETENTATIVA_S}s")
        return False

    if resp.status_code == 200:
        dados = resp.json()
        (pasta / "resultado_api.json").write_text(json.dumps(dados, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
        mover_pasta(pasta, ENVIADOS)
        veredito = "E ARARA-AZUL" if dados.get("arara_presente") else "nao e arara"
        print(f"  [envio] {pasta.name}: {veredito} "
              f"({dados.get('frames_com_arara')}/{dados.get('frames_total')} frames, "
              f"conf max {dados.get('conf_maxima', 0):.2f})")
        return True
    if 400 <= resp.status_code < 500:
        # erro do pedido: reenviar nao resolve -> separa para analise manual
        (pasta / "erro_api.txt").write_text(f"{resp.status_code}\n{resp.text}", encoding="utf-8")
        mover_pasta(pasta, REJEITADOS)
        print(f"  [envio] {pasta.name}: REJEITADO pela API ({resp.status_code}); veja {REJEITADOS}")
        return True
    print(f"  [envio] {pasta.name}: erro {resp.status_code} na API; "
          f"nova tentativa em {INTERVALO_RETENTATIVA_S}s")
    return False


class Enviador(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.acordar = threading.Event()
        self.parar = threading.Event()

    def run(self):
        while True:
            self.enviar_pendentes()
            if self.parar.is_set():
                return
            self.acordar.wait(INTERVALO_RETENTATIVA_S)
            self.acordar.clear()

    def enviar_pendentes(self):
        if not PENDENTES.exists():
            return
        for pasta in sorted(p for p in PENDENTES.iterdir() if p.is_dir()):
            if not enviar_avistamento(pasta):
                return

    def encerrar(self, timeout: float = 30.0):
        """Faz uma ultima tentativa de envio e espera ate `timeout` segundos."""
        self.parar.set()
        self.acordar.set()
        self.join(timeout)


# ------------------------------------------------------------------
# Tela
# ------------------------------------------------------------------
def desenhar(frame, caixas, passaro_na_cena, estado, av, t, fps_cam, ms_inferencia):
    for (x1, y1, x2, y2, conf) in caixas:
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 200, 0), 2)
        cv2.putText(frame, f"bird {conf:.2f}", (x1, max(20, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)

    status = "PASSARO DETECTADO" if passaro_na_cena else "sem passaro"
    cor = (0, 200, 0) if passaro_na_cena else (180, 180, 180)
    cv2.putText(frame, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, cor, 2)

    if av is None:
        txt, cor = "sem avistamento", (180, 180, 180)
    elif estado == ATIVO:
        txt = f"AVISTAMENTO {av.id[-6:]} | {t - av.t_inicio:.0f}s | {len(av.frames)} frames"
        cor = (0, 200, 0)
    else:
        resta = max(SEGUNDOS_SEM_PASSARO - (t - av.t_ultimo_passaro), 0.0)
        txt, cor = f"ENCERRANDO {av.id[-6:]} em {resta:.1f}s", (0, 165, 255)
    cv2.putText(frame, txt, (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.6, cor, 2)

    cv2.putText(frame, f"camera: {fps_cam:.0f} fps | RetinaNet a cada {ANALISAR_A_CADA} frames"
                       f" | inferencia: {ms_inferencia:.0f} ms",
                (10, frame.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


# ------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sem-janela", action="store_true", help="Processa a fonte sem abrir uma janela")
    args = parser.parse_args()
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    prever = carregar_detector_aves(device, minimo=CONF)
    print(f"Modelo: {MODELO} | dispositivo: {device}")

    cap = abrir_camera(CAMERA)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Não consegui abrir a fonte {CAMERA!r}.")
    relogio = criar_relogio(cap, CAMERA)
    n_pendentes = len([p for p in PENDENTES.iterdir() if p.is_dir()]) if PENDENTES.exists() else 0

    enviador = None
    if API_URL:
        enviador = Enviador()
        enviador.start()
        print(f"Envio para a nuvem: {API_URL} ({n_pendentes} avistamento(s) pendente(s) da ultima vez)")
    else:
        print(f"Envio para a nuvem DESATIVADO (API_URL = None). Avistamentos ficam em {PENDENTES}")

    n_frame, n_inferencias, n_com_passaro = 0, 0, 0
    n_avistamentos, n_frames_salvos = 0, 0
    caixas, passaro_na_cena, ms_inferencia = [], False, 0.0
    t_ultimo, fps_cam = time.perf_counter(), 0.0
    estado, av = OCIOSO, None
    pre_avistamento: list[tuple[float, float, object]] = []   # ate K frames antes de confirmar
    motivo_saida = "fim_da_fonte"

    def fechar(motivo: str) -> None:
        nonlocal n_avistamentos, n_frames_salvos
        salvos = fechar_avistamento(av, motivo)
        if salvos:
            n_avistamentos += 1
            n_frames_salvos += salvos
            if enviador:
                enviador.acordar.set()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                print("Fim do video ou falha ao ler a camera.")
                break
            n_frame += 1
            t = relogio()

            # FPS da camera (media movel simples)
            agora = time.perf_counter()
            fps_cam = 0.9 * fps_cam + 0.1 * (1.0 / max(agora - t_ultimo, 1e-6))
            t_ultimo = agora

            # so roda o RetinaNet a cada N frames; nos outros reaproveita as ultimas caixas
            if n_frame % ANALISAR_A_CADA == 0:
                t0 = time.perf_counter()
                imagem = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                caixas_tensor, scores = prever(imagem)
                caixas = [(*map(int, coords), score) for coords, score in
                          zip(caixas_tensor.cpu().tolist(), scores.cpu().tolist())]
                ms_inferencia = (time.perf_counter() - t0) * 1000
                n_inferencias += 1
                passaro_na_cena = len(caixas) > 0
                conf_max = max((c[4] for c in caixas), default=0.0)

                # ---- maquina de estados ----
                if passaro_na_cena:
                    n_com_passaro += 1
                    if av is None:
                        # ainda nao confirmado: precisa de K analises SEGUIDAS
                        pre_avistamento.append((t, conf_max, frame.copy()))
                        if len(pre_avistamento) >= K_ANALISES_INICIO:
                            av = Avistamento.abrir(t_inicio=pre_avistamento[0][0], t_atual=t)
                            for tp, cp, fp in pre_avistamento:
                                av.registrar(tp, cp, fp)
                            pre_avistamento.clear()
                            estado = ATIVO
                            print(f"[{time.strftime('%H:%M:%S')}] avistamento {av.id} INICIADO "
                                  f"(conf: {conf_max:.2f})")
                    else:
                        av.registrar(t, conf_max, frame)
                        estado = ATIVO
                else:
                    pre_avistamento.clear()
                    if av is not None:
                        estado = ENCERRANDO

                # ---- transicoes por tempo ----
                if av is not None:
                    if t - av.t_ultimo_passaro >= SEGUNDOS_SEM_PASSARO:
                        fechar("sem_passaro")
                        av, estado = None, OCIOSO
                    elif t - av.t_inicio >= DURACAO_MAXIMA_S:
                        anterior = av
                        fechar("duracao_maxima")
                        av = Avistamento.abrir(t_inicio=t, t_atual=t, visita_id=anterior.visita_id,
                                               parte=anterior.parte + 1)
                        av.t_ultimo_passaro = anterior.t_ultimo_passaro
                        print(f"[{time.strftime('%H:%M:%S')}] visita {anterior.visita_id} continua: "
                              f"parte {av.parte} ({av.id})")

            if not args.sem_janela:
                desenhar(frame, caixas, passaro_na_cena, estado, av, t, fps_cam, ms_inferencia)
                cv2.imshow(JANELA, frame)
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27) or cv2.getWindowProperty(JANELA, cv2.WND_PROP_VISIBLE) < 1:
                    motivo_saida = "encerrado_pelo_usuario"
                    break
    finally:
        cap.release()
        if not args.sem_janela:
            cv2.destroyAllWindows()
        if av is not None:
            fechar(motivo_saida)
        if enviador:
            print("Aguardando os ultimos envios (ate 30 s)...")
            enviador.encerrar()

    print("\n==== RESUMO DA SESSAO ====")
    print(f"Frames lidos:                 {n_frame}")
    print(f"Frames analisados pelo RetinaNet:  {n_inferencias} "
          f"({100 * n_inferencias / max(n_frame, 1):.0f}% dos frames)")
    print(f"Analises com passaro:         {n_com_passaro}")
    print(f"Avistamentos fechados:        {n_avistamentos}")
    print(f"Frames guardados p/ a nuvem:  {n_frames_salvos} "
          f"({100 * n_frames_salvos / max(n_frame, 1):.1f}% dos frames lidos)")
    if PENDENTES.exists():
        restantes = len([p for p in PENDENTES.iterdir() if p.is_dir()])
        if restantes:
            print(f"Ainda pendentes de envio:     {restantes} (em {PENDENTES})")


if __name__ == "__main__":
    main()
