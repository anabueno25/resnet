# Experimento ResNet para detecção de arara-azul

A implementação principal usa RetinaNet com backbone ResNet-50-FPN v2. O experimento baixa os dados do iNaturalist, cria as caixas e treina uma nova cabeça de detecção para arara-azul. O pré-treino genérico COCO serve para autorrotular aves e inicializar o detector antes do treinamento da espécie.

## Executar o experimento

Na raiz do projeto, com PyTorch e Torchvision compatíveis, execute:

```powershell
python -u resnet/executar.py --comparar-yolo
```

O parâmetro opcional `--comparar-yolo` reavalia o checkpoint existente do YOLO no mesmo teste e mede o custo na mesma máquina. O treino da ResNet usa exclusivamente o dataset gerado em `resnet/dataset`. O modo padrão solicita até 2.000 fotos positivas e até 80 por espécie negativa e executa 60 épocas. Ao terminar, o pipeline grava `relatorio.md` e `teste/comparacao.json` no diretório da execução. A execução de 60 épocas com o split já preparado usa `resnet/runs/retinanet_60/`.

| Código original | Implementação ResNet | Saída |
|---|---|---|
| `1_baixar_imagens.py` e `6_baixar_negativas.py` | `baixar.py` com `--tipo positivas`, `negativas` ou `todas` | Fotos e CSVs de atribuição em `dataset/` |
| `2_autorotular.py` | `autorotular.py` | Caixas no formato YOLO, imagens aproveitadas, descartes e resumo |
| `3_preparar_dataset.py` e `7_preparar_com_negativas.py` | `preparar_dataset.py` com negativas por padrão e `--sem-negativas` opcional | `dataset/final/`, com treino, validação e teste estratificados |
| `4_treinar.py` | `treinar.py` | `epocas.csv`, `treinamento.json`, `best.pt` e `last.pt` |
| `5_testar.py` | `comparar.py` | JSON, CSV por imagem e exemplos com caixas |
| `8_experimento_cinza.py` | `executar.py --pular-preparacao --cinza` | `runs/retinanet_cinza/` |
| `9_treinar_rtdetr.py` | `executar.py --pular-preparacao --arquitetura fasterrcnn` | Segundo detector com ResNet-50 em `runs/fasterrcnn/` |
| `10_webcam_passaros.py` | `webcam_passaros.py` | `avistamentos/` e resumo da sessão |
| `api.py` | `api.py` | Endpoints equivalentes aos da API original |

O download pode ser retomado com o mesmo comando e reaproveita as fotos creditadas. Para executar só o restante depois do download, use `--pular-download`. Se a preparação já terminou, use `--pular-preparacao`. Para repetir o treino em uma pasta separada, informe `--saida`.

Para rodar foto nova ou uma pasta de fotos:

```powershell
python resnet/comparar.py --entrada caminho/da/foto.jpg --retina resnet/runs/retinanet/best.pt --saida resnet/runs/predicoes
```

## Medição

O teste é reservado antes do treino. A divisão usa semente 42, em torno de 70% para treino, 20% para validação e 10% para teste, com os grupos positivo e negativo estratificados e cópias exatas deduplicadas pelo SHA-256. Negativas entram com alvos vazios. A avaliação de caixas calcula mAP@0,50 e mAP@0,50–0,95 com o avaliador COCO, além de precisão, revocação e F1 em IoU de 0,50 com confiança mínima de 0,55. A avaliação de presença registra precisão, recall, F1, acurácia e matriz de confusão com o mesmo limiar de confiança.

O benchmark mede latência média e p95, FPS equivalente, memória CUDA alocada pelo PyTorch, parâmetros e tamanho dos checkpoints. Usa lote 1 em FP32, com entrada de 640 × 640 e dez inferências de aquecimento. A latência inclui pré-processamento, modelo, pós-processamento e transferência das caixas para a CPU. Cada época registra tempo de treino, tempo de validação e pico de memória de treino. O treinamento em CUDA usa precisão mista por padrão.

As caixas do teste são automáticas e podem carregar erros do detector COCO usado na rotulagem. A comparação com o YOLO mede os dois modelos no mesmo conjunto novo, mas a divisão de treino histórica do YOLO não está disponível para verificar sobreposição de observações. Trate a comparação como desempenho nesta amostra. A avaliação de generalização dos dois modelos exige um conjunto externo com anotação revisada.

## Dependências e integração

O fluxo usa `requests`, `Pillow`, `numpy`, `torch`, `torchvision` e `pycocotools`. A opção de comparar com o YOLO também usa `ultralytics`. O Torchvision busca os pesos genéricos COCO na primeira execução se estiverem fora do cache.

Para usar a câmera, instale `opencv-python` e execute `python resnet/webcam_passaros.py`. Defina `RESNET_CAMERA` para selecionar outra câmera, vídeo ou fluxo RTSP. Use `--sem-janela` para processar sem abrir a interface. O envio de avistamentos é habilitado quando `RESNET_API_URL` está configurada.

Para usar a API, instale `boto3 fastapi python-multipart uvicorn`, configure as credenciais AWS e defina `RESNET_S3_BUCKET` e `RESNET_S3_TRUSTED_BUCKET`. A API carrega `runs/retinanet/best.pt` por padrão e aceita `RESNET_PESOS` para selecionar outro checkpoint RetinaNet.

```powershell
python -m uvicorn api:app --app-dir resnet --port 8001
```
