# Piece Shift Detector v3

Detector temporal auditável para identificar quando uma peça impressa se solta
ou se desloca fisicamente sobre a mesa. A decisão é feita por visão clássica:
registro geométrico, diferença temporal, fluxo óptico, massa/contorno e
persistência. YOLO não participa da decisão.

O módulo é orientado a integração de produção, mas não é um dispositivo de
segurança certificado. Ele nunca envia comandos à impressora. Em vez disso,
expõe:

- `pre_alert`: possível início de instabilidade, útil para aumentar a cadência,
  preservar vídeo e pedir inspeção;
- `confirmed_shift`: translação persistente da mesma massa em relação à mesa;
- `auto_pause_eligible`: recomendação separada e mais conservadora, bloqueada
  quando a visão está degradada ou falta evidência adicional.

## Resultado no vídeo real fornecido

Execução contínua desde 96 s, incluindo crescimento, timelapse, reflexos,
movimento do conjunto e o deslocamento real:

| Estado | Frame | Tempo | Latência desde o primeiro sinal |
|---|---:|---:|---:|
| `pre_alert` | 6118 | 101,966667 s | 0 ms |
| `confirmed_shift` | 6121 | 102,016667 s | 50 ms |

Não houve `pre_alert` nem `confirmed_shift` antes do evento real nesse trecho.
O gate observou 382 frames e a análise pesada processou 76, redução de 80,1%.
O vídeo de 123 MB não faz parte do repositório público.

O `pre_alert` no primeiro frame é deliberadamente classificado como
instabilidade de massa: naquele instante o par ocupado/desocupado é forte, mas
a âncora inferior ainda não tem fluxo confiável. A confirmação só ocorre após
movimento coerente da trilha e persistência da massa deslocada.

## Arquitetura

### 1. Gate leve em todos os frames

Uma imagem de baixa resolução é normalizada por luminância e registrada por
phase correlation. O gate mede proporção alterada, maior componente e força da
diferença. Ele não confirma deslocamentos; apenas:

- congela a referência confiável;
- muda a análise pesada de 8 FPS para até 60 FPS;
- fornece evidência de início para `pre_alert`.

Isso evita escolher entre baixo consumo em operação normal e baixa latência no
evento.

### 2. Registro no plano da mesa

O frame pesado é alinhado por ORB + homografia robusta. Phase correlation é o
fallback. A homografia é rejeitada por erro, área projetada, condição numérica
e deslocamento de cantos. A qualidade do registro alimenta uma máquina de
saúde independente:

- `warming_up`;
- `healthy`;
- `degraded`;
- `lost`.

`confirmed_shift` e `auto_pause_eligible` falham de forma fechada: não são
liberados sem visão saudável e uma sequência de recuperações válidas.

### 3. Referência dupla e adaptativa

- Em operação normal, o gate autoriza uma referência recente a acompanhar
  crescimento legítimo e iluminação.
- Durante suspeita, pré-alerta ou confirmação, a referência congela.
- Uma EMA lenta mantém adaptação fora da massa protegida.
- Gaps longos de stream descartam o fluxo de curto prazo em vez de comparar
  frames temporalmente incompatíveis.

### 4. Massa, âncora e trilha

Componentes passam por área, aspecto, `extent`, `solidity` e
`filamentarity`. Esta última combina densidade de bordas e resposta
Laplaciana para separar uma massa rígida de uma nuvem de fios. Para cada
candidato, o detector calcula:

- diferença atual × referência;
- diferença atual × anterior;
- par de massa desocupada/ocupada;
- Lucas–Kanade com verificação forward/backward;
- fluxo denso em resolução reduzida;
- movimento da âncora inferior;
- movimento local da mesa;
- residual `âncora da peça − mesa local`;
- identidade, idade e continuidade da trilha.

Votos de contornos diferentes não podem ser misturados. Uma rota de
confirmação por massa persistente só é válida se a mesma trilha já apresentou
movimento coerente suficiente.

### 5. Semente opcional da peça

`part_seed_polygons` define a região física inferior de cada peça. É opcional,
mas fortemente recomendado em instalações fixas ou quando o app recebe a
posição do fatiador. Ele impede que o topo crescente seja confundido com o
contato na mesa.

Sem semente, o detector usa a massa de mudança expandida e mantém os mesmos
filtros, com menos informação geométrica.

### 6. Tempo real, não “número mágico de frames”

As janelas têm limite por contagem e por segundos. Assim, a política conserva o
significado ao alternar entre 8, 30 e 60 FPS.

## Defesas contra falsos positivos

| Interferência | Defesas principais |
|---|---|
| Bico/eixo | gate não confirma; massa pareada, forma, trilha e persistência |
| Mesa/câmera | homografia/phase, mesa local e residual peça − mesa |
| Luz/reflexo | normalização LAB, limiar por MAD e votação temporal |
| Texto/overlay | `ignore_rects` e ROI validada |
| Crescimento normal | referência recente e âncora inferior fixa |
| Spaghetti/stringing | solidez, extent, filamentarity, massa pareada e trilha |
| Corte de cena | saúde degradada e reaquecimento da referência |
| Falha de optical flow | residual zerado; nunca subtrai “mesa” de uma peça não rastreada |
| Gap de stream | fluxo curto descartado e reancorado |

## Instalação

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
```

No Windows:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -e .
```

## Uso recomendado

```bash
piece-shift-detector video.mp4 \
  --output runs/video-01 \
  --roi-file config/roi.example.json \
  --analysis-fps 8 \
  --burst-fps 60 \
  --debug-video \
  --json-lines
```

Reprodução do vídeo fornecido:

```bash
piece-shift-detector videoteste.mp4 \
  --output runs/videoteste-v3 \
  --start 96 --end 102.35 \
  --roi-file config/videoteste.roi.json \
  --json-lines
```

`--sample-fps` continua disponível para compatibilidade. Ele fixa as duas
cadências pesadas; o gate ainda observa os frames de entrada.

Em stream contínuo:

```python
from piece_shift_detector import (
    AdaptiveShiftPipeline,
    DetectorConfig,
    PieceShiftDetector,
)
from piece_shift_detector.masks import MaskSpec

config = DetectorConfig()
masks = MaskSpec.from_json("config/printer-01.roi.json")
detector = PieceShiftDetector(config, masks)
pipeline = AdaptiveShiftPipeline(detector, config=config, mask_spec=masks)

output = pipeline.process(frame, frame_index, timestamp_seconds)
if output.detection and output.detection.transition:
    publish(output.detection)
```

Uma instância pertence a um stream/câmera. Não compartilhe a mesma máquina de
estado entre impressoras.

## ROI, semente e conversão para milímetros

As coordenadas do arquivo são medidas no frame original:

```json
{
  "bed_polygon": [[90, 110], [1190, 105], [1240, 670], [55, 680]],
  "registration_polygon": null,
  "ignore_rects": [[0, 0, 1280, 75], [0, 650, 1280, 70]],
  "part_seed_polygons": [
    [[490, 330], [690, 330], [690, 540], [490, 540]]
  ],
  "metric_calibration": {
    "image_points": [[90, 110], [1190, 105], [1240, 670], [55, 680]],
    "world_points_mm": [[0, 0], [220, 0], [220, 220], [0, 220]]
  }
}
```

- `bed_polygon`: plano útil da mesa;
- `registration_polygon`: região rígida e texturizada; quando `null`, usa uma
  faixa interna da mesa;
- `ignore_rects`: textos, timestamps, logotipos e barras;
- `part_seed_polygons`: parte inferior das peças estáveis;
- `metric_calibration`: quatro ou mais correspondências imagem ↔ mesa.

ROI ampla demais, pequena demais, sem área de registro ou sem textura é
rejeitada antes da análise. A auditoria gera `roi_preview.jpg`,
`roi_mask.png`, `registration_mask.png` e `roi_diagnostics.json`.

Não use parede ou chassi como referência quando a própria mesa se move no
vídeo. A região de registro deve pertencer ao mesmo plano rígido da mesa.

## Calibração automática com vídeo normal

Use somente um trecho conhecido como normal, com bico, eixo, reflexos,
movimentos e alturas representativos:

```bash
piece-shift-detector normal-run.mp4 \
  --output runs/calibration-printer-01 \
  --start 0 --end 120 \
  --roi-file config/printer-01.roi.json \
  --calibrate-normal config/printer-01.calibrated.json
```

O calibrador:

1. usa apenas amostras estáveis e com visão saudável;
2. normaliza pixels para a diagonal de referência;
3. calcula mediana, MAD, percentil conservador e máximos;
4. recomenda pisos para deslocamento, score e gate;
5. não escreve a configuração se houver evento, poucas amostras ou saúde
   insuficiente.

O relatório fica em `calibration_report.json`. Por padrão são exigidas 120
amostras pesadas saudáveis e pelo menos 90% de disponibilidade visual.

Calibração normal não substitui validação positiva. Depois, teste ao menos três
deslocamentos reais por cor, posição, altura e tamanho de peça relevantes.

## Limites principais

Todos os pixels abaixo são definidos na diagonal de referência de 800 px e
escalados automaticamente:

| Campo | Default | Efeito |
|---|---:|---|
| `min_pre_anchor_shift_px` | 2,0 | residual mínimo para voto normal |
| `min_confirm_anchor_shift_px` | 3,8 | residual mínimo de confirmação |
| `strong_pre_raw_anchor_px` | 15,0 | salto bruto para pré-alerta imediato |
| `mass_instability_pre_px` | 8,0 | massa deslocada para início sem âncora |
| `strong_confirm_residual_px` | 12,0 | confirmação imediata muito forte |
| `pre_alert_score` | 0,48 | score de possível instabilidade |
| `confirmed_score` | 0,70 | score de deslocamento confirmado |
| `confirm_hits` | 3 | votos fortes na janela de 0,75 s |
| `pause_min_score` | 0,78 | piso da recomendação de pausa |

Para reduzir falsos positivos, ajuste primeiro ROI, semente, saúde do registro e
calibração. Subir scores sem olhar overlays costuma esconder a causa.

## Saídas auditáveis

```text
runs/video-01/
├── annotated.mp4
├── frame_metrics.csv
├── events.csv
├── summary.json
├── roi_preview.jpg
├── roi_mask.png
├── registration_mask.png
├── roi_diagnostics.json
└── events/event_0001/
    ├── pre_alert_frame_.../
    └── confirmed_shift_frame_.../
```

Cada transição salva:

- frame atual;
- baseline;
- frame anterior;
- máscara e overlay de diferença;
- overlay de fluxo;
- bbox/trilha final;
- contexto anterior em imagens;
- métricas completas em JSON.

`frame_metrics.csv` inclui saúde, qualidade de registro, gate, modo
normal/burst, trilha, deslocamento px/mm, massa, score e bloqueios de pausa.
`summary.json` usa schema 2, registra hash da configuração, desempenho, resets,
eventos e disponibilidade visual. JSONs são substituídos atomicamente.

## Política de integração

- `pre_alert`: preserve buffer, aumente inspeção e avise; não pause.
- `confirmed_shift`: alerta de alta prioridade.
- `auto_pause_eligible`: ainda aplique regras do produto, estado da impressora
  e mecanismo de recuperação.
- `vision_degraded`/`vision_lost`: exiba que a supervisão visual perdeu
  confiabilidade. Ausência de alerta não significa ausência de risco.

Uma pausa automática deve ser idempotente, possuir timeout e registrar qual
evento/trilha a motivou. O firmware continua responsável por proteções térmicas
e elétricas.

## Testes e CI

```bash
pip install -e ".[dev]"
ruff check src tests scripts
pytest -q
```

Os testes cobrem:

- deslocamento gradual e confirmação;
- gate, burst e redução de análise pesada;
- jitter, luz e bico transitório;
- crescimento vertical com contato fixo;
- corte de cena;
- trilhas de massas distintas;
- ROI sem textura em fail-closed;
- escala por resolução;
- homografia em milímetros;
- calibração normal e rejeição de vídeo contaminado.

O GitHub Actions executa lint e testes em Python 3.10, 3.11 e 3.12.

Com o vídeo local, a matriz real reproduz dois deslocamentos e quatro janelas
negativas, incluindo spaghetti e corte de cena:

```bash
python scripts/validate_video_regression.py videoteste.mp4
```

As expectativas versionadas ficam em
`config/videoteste.regression.json`; o binário do vídeo permanece fora do
repositório.

## Limitações conhecidas

- Uma peça lisa, transparente ou da mesma aparência da mesa reduz features.
- Oclusão total do contato pelo cabeçote pode deixar o evento em `pre_alert`
  até a visão recuperar.
- Sem `part_seed_polygons`, a separação entre topo crescente e contato é menos
  forte.
- O stream deve iniciar mostrando a impressora/mesa esperada. Um app de
  produção deve validar uma assinatura visual provisionada ou um sinal
  externo de “câmera na impressora” antes de aquecer o baseline.
- A homografia métrica assume peça e mesa aproximadamente coplanares.
- O benchmark offline inclui decodificação e escrita de auditoria; valide
  latência no hardware, codec e número de câmeras do produto.
- Antes de pausa automática, faça validação com um conjunto maior de vídeos
  positivos e negativos. Um único vídeo não mede taxa de falso positivo.
