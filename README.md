# Piece Shift Detector v5

Detector temporal auditável para identificar quando uma peça impressa se solta
ou se desloca fisicamente sobre a mesa. A decisão é feita por visão clássica:
registro geométrico, diferença temporal, fluxo óptico, massa/contorno e
persistência. YOLO não participa da decisão.

O v5 é um candidato de engenharia para integração industrial, mas só pode ser
chamado de industrialmente qualificado depois de passar o gate estatístico no
hardware e nas câmeras de destino. Ele não é um dispositivo de segurança
certificado e nunca envia comandos diretamente à impressora. Em vez disso,
expõe:

- `pre_alert`: possível início de instabilidade, útil para aumentar a cadência,
  preservar vídeo e pedir inspeção;
- `confirmed_shift`: translação persistente da mesma massa em relação à mesa;
- `auto_pause_eligible`: recomendação separada e mais conservadora, bloqueada
  quando a visão está degradada ou falta evidência adicional.

## Resultado nos vídeos reais fornecidos

A regressão v5 usa seis deslocamentos independentes e seis janelas negativas.
Cada janela começa antes do evento e adquire seu próprio baseline. Os tempos
abaixo são da build v5 com diagonal de trabalho de 640 px:

| Caso | `pre_alert` | `confirmed_shift` | Latência |
|---|---:|---:|---:|
| Peça roxa (vídeo novo) | 2,266667 s | 2,333333 s | 67 ms |
| Torre/colapso | 32,966667 s | 33,000000 s | 33 ms |
| Peça azul | 101,966667 s | 102,000000 s | 33 ms |
| Disco branco | 166,516667 s | 166,550000 s | 33 ms |
| Peça sob luz vermelha | 178,300000 s | 178,333333 s | 33 ms |
| Peça prata | 216,266667 s | 216,300000 s | 33 ms |

Dois spaghettis com footprint fixo, duas janelas normais, outro spaghetti sem
translação rígida e um corte de cena terminaram sem evento. A matriz
metamórfica aplica jitter, perspectiva, flicker, dominante vermelha, blur,
ruído e JPEG: 21/21 combinações passaram. As variantes não são contadas como
novos vídeos independentes. Os vídeos permanecem fora do repositório.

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

O frame pesado avalia três candidatos de registro: ORB + homografia, ORB +
afim parcial e phase correlation. O melhor candidato válido é escolhido por
qualidade, erro e complexidade geométrica: afim é preferida quando explica a
mesa tão bem quanto uma homografia. Transformações são rejeitadas por erro,
área projetada, condição numérica e deslocamento de cantos.

Uma câmera pode definir vários `registration_polygons`, usando manchas
texturizadas estáticas em lados diferentes da mesa. As sementes das peças são
sempre removidas dessas regiões. Cada patch é auditado separadamente e precisa
participar de um consenso mínimo; uma região boa não pode esconder duas ruins.
Blur, contraste, clipping, salto de luminância e dominante de cor também
alimentam uma máquina de saúde independente:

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
- pose rígida da massa: rotação, escala, inliers e erro de reprojeção.

Votos de contornos diferentes não podem ser misturados. Uma semente física
calibrada preserva a identidade mesmo se o contorno fragmentar ou fundir. Uma rota de
confirmação por massa persistente só é válida se a mesma trilha já apresentou
movimento coerente suficiente.

### 5. Semente opcional da peça

`part_seed_polygons` define a região física inferior de cada peça. É opcional,
mas fortemente recomendado em instalações fixas ou quando o app recebe a
posição do fatiador. Ele impede que o topo crescente seja confundido com o
contato na mesa.

Sem semente, o detector usa a massa de mudança expandida e mantém os mesmos
filtros, com menos informação geométrica.

### 6. Rota de perda abrupta de contato

Um salto grande pode fazer Lucas–Kanade perder a peça: ela sai da semente antes
que exista um vetor confiável. O v5 trata esse caso separadamente usando:

- movimento denso forte entre frames;
- mudança do footprint original da semente;
- coerência do fluxo e massa ocupada/desocupada no instante inicial;
- mesma trilha e footprint persistentemente alterado após o salto;
- duração mínima e número mínimo de votos.

O evento recebe `trigger_type: "contact_loss"`. Depois de confirmado, o alerta
fica enclavado até reset/troca de cena/fim do job, evitando duplicar a mesma
falha. Essa rota pode confirmar o alerta, mas não satisfaz sozinha
`auto_pause_eligible`: uma pausa automática continua exigindo score,
deslocamento, pose rígida e visão saudável.

### 7. Aquisição e rearme

O baseline usa uma cadência própria de 24 FPS durante aquisição/reaquisição.
Depois que a visão fica saudável, existe uma janela de rearme de 0,75 s.
Mudança de cena, gap de stream ou perda de registro limpa votos curtos e
desarma o alerta. Isso elimina eventos produzidos pela própria inicialização.

### 8. Tempo real, não “número mágico de frames”

As janelas têm limite por contagem e por segundos. Assim, a política conserva o
significado ao alternar entre 8, 30 e 60 FPS.

## Defesas contra falsos positivos

| Interferência | Defesas principais |
|---|---|
| Bico/eixo | gate não confirma; massa pareada, forma, trilha e persistência |
| Mesa/câmera | homografia/phase, mesa local e residual peça − mesa |
| Luz/reflexo | normalização fotométrica, limiar por MAD, forma e votação temporal |
| Texto/overlay | `ignore_rects` e ROI validada |
| Crescimento normal | referência recente e âncora inferior fixa |
| Spaghetti/stringing | solidez, extent, filamentarity, massa pareada e trilha |
| Corte de cena | saúde degradada e reaquecimento da referência |
| Falha de optical flow | residual zerado; nunca subtrai “mesa” de uma peça não rastreada |
| Salto além da semente | rota `contact_loss` com footprint persistente; pausa automática bloqueada |
| Gap de stream | fluxo curto descartado e reancorado |
| Aquisição/recovery | análise a 24 FPS e rearme temporal fail-closed |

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
  --warmup-fps 24 \
  --analysis-fps 8 \
  --burst-fps 60 \
  --debug-video \
  --json-lines
```

Reprodução do vídeo fornecido:

```bash
piece-shift-detector videoteste.mp4 \
  --output runs/videoteste-v5 \
  --start 96 --end 102.35 \
  --roi-file config/videoteste.roi.json \
  --json-lines
```

`--sample-fps` continua disponível para compatibilidade. Ele fixa as três
cadências pesadas; o gate ainda observa os frames de entrada.

Em stream contínuo:

```python
from piece_shift_detector import (
    DetectorConfig,
    RealtimeShiftService,
    SafetyFusion,
)
from piece_shift_detector.masks import MaskSpec

config = DetectorConfig()
masks = MaskSpec.from_json("config/printer-01.roi.json")
fusion = SafetyFusion()

def publish_result(output):
    decision = fusion.combine(
        output.result,
        latest_yolo_faults(),
        now_seconds=output.packet.time_seconds,
    )
    publish(decision)

service = RealtimeShiftService(config, masks, on_result=publish_result)
service.start()
try:
    for frame_index, timestamp_seconds, frame in camera:
        service.submit(frame, frame_index, timestamp_seconds)
        watchdog(service.stream_health())
finally:
    service.stop()
```

O runtime usa um worker pesado e um buffer de último quadro. Se a câmera
entregar mais frames do que a CPU consegue analisar, frames velhos são
substituídos e contados em `stale_frame_drops`; não se acumula atraso. Exporte
`end_to_end_p95_seconds`, `input_gap_warnings`, disponibilidade visual e
throughput.

Uma instância pertence a um stream/câmera/job. Não compartilhe a mesma máquina
de estado entre impressoras. Reinício exige novo warm-up; restaurar baseline
antigo após reinício é intencionalmente proibido.

## ROI, semente e conversão para milímetros

As coordenadas do arquivo são medidas no frame original:

```json
{
  "profile_id": "printer-01-camera-main",
  "bed_polygon": [[90, 110], [1190, 105], [1240, 670], [55, 680]],
  "registration_polygons": [
    [[100, 120], [380, 118], [390, 245], [105, 250]],
    [[900, 125], [1180, 120], [1200, 255], [910, 250]]
  ],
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
- `registration_polygons`: uma ou mais regiões rígidas/texturizadas; quando
  omitido, usa uma faixa interna da mesa;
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
| `contact_loss_min_motion_px` | 6,0 | salto denso mínimo da rota de perda de contato |
| `contact_loss_min_score` | 0,55 | score mínimo do início abrupto |
| `contact_loss_confirm_hits` | 2 | footprints persistentes após o primeiro sinal |
| `contact_loss_confirm_seconds` | 0,03 | duração mínima antes da confirmação |
| `strong_confirm_residual_px` | 12,0 | confirmação imediata muito forte |
| `pre_alert_score` | 0,55 | score de possível instabilidade normal |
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

`frame_metrics.csv` inclui saúde, qualidade do frame, consenso/erro por patch,
rearme, registro, gate, modo warmup/normal/burst, trilha, pose rígida,
footprint, score de perda de contato, deslocamento px/mm, massa e bloqueios de
pausa. `summary.json` usa schema 4 e registra perfil de máscara, SHA-256 do
input e da configuração, integridade do intervalo, desempenho, resets,
eventos e disponibilidade pós-armamento. JSONs são substituídos atomicamente.

## Fusão segura com YOLO26

`SafetyFusion` recebe as falhas do YOLO e a decisão temporal como canais
independentes:

| Evidência | Saída |
|---|---|
| Somente YOLO | alerta de falha de impressão; nunca `confirmed_shift` |
| Somente `pre_alert` temporal | inspeção/buffer; nunca pausa |
| YOLO + `pre_alert` | severidade maior, ainda sem confirmação física |
| `confirmed_shift` temporal | alerta crítico de deslocamento |
| `auto_pause_eligible` temporal | pode solicitar pausa idempotente |
| visão `degraded/lost` | supervisão indisponível explícita |

YOLO não precisa reconhecer bico, mesa ou peça normal para essa fusão. Ele
continua especializado nas classes de falha; o detector temporal responde
somente à perda/deslocamento do footprint relativo à mesa.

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

## Qualificação industrial

Acurácia observada não é qualificação. Gere regressões rotuladas e execute:

```bash
python scripts/validate_video_regression.py \
  videoplayback.mp4 \
  --manifest config/videoplayback.regression.json \
  --stress-profiles \
none,camera_jitter,bed_perspective,light_flicker,red_cast,blur_compression,combined_conservative \
  --output runs/stress

python scripts/build_qualification_report.py \
  runs/stress/regression_report.json \
  runs/field/regression_report.json \
  --policy config/industrial-qualification.example.json \
  --output runs/qualification-report.json
```

O relatório separa evidência independente de variantes metamórficas e calcula:

- sensibilidade e intervalo Wilson 95%;
- falsos alertas/hora e limite superior Poisson 95%;
- latência p95 de pré-alerta/confirmação;
- disponibilidade visual pós-armamento;
- capacidade do kernel ÷ cadência configurada;
- cobertura e aprovação dos perfis de estresse.

Há gates distintos para alerta auxiliar e pausa automática. Consulte
`docs/industrial-runbook.md`; não habilite pausa enquanto o gate
`automatic_pause` estiver `NOT QUALIFIED`.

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
- salto abrupto para fora da semente;
- confirmação sem autorização automática de pausa;
- múltiplas regiões de registro;
- consenso independente entre patches da mesa;
- blur, exposição, contraste e salto de cor/luminância;
- pose rígida e bloqueios conservadores de pausa;
- latch de alarme e identidade por semente após fragmentação;
- runtime sem backlog e watchdog do stream;
- fusão YOLO que não pode confirmar deslocamento;
- perfis metamórficos determinísticos;
- gates estatísticos de qualificação;
- rearme após baseline;
- trilhas de massas distintas;
- ROI sem textura em fail-closed;
- escala por resolução;
- homografia em milímetros;
- calibração normal e rejeição de vídeo contaminado.

O GitHub Actions executa lint e testes em Python 3.10, 3.11 e 3.12.

Com os vídeos locais, as matrizes reproduzem seis deslocamentos e seis janelas
negativas, incluindo luz vermelha, dois novos spaghettis e corte de cena:

```bash
python scripts/validate_video_regression.py videoteste.mp4
python scripts/validate_video_regression.py \
  videoplayback.mp4 \
  --manifest config/videoplayback.regression.json
```

Cada caso pode selecionar seu próprio perfil de ROI em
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
