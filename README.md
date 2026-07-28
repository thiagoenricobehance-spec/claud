# Piece Shift Detector v2

Detector temporal independente para identificar quando uma peça impressa se
solta ou se desloca fisicamente sobre a mesa. Ele **não usa YOLO para decidir**:
o sinal vem de registro da mesa, mudança de massa/contorno, fluxo óptico e
persistência temporal.

O módulo foi desenhado como alerta auxiliar. `pre_alert` serve para antecipar
uma instabilidade; `confirmed_shift` exige evidência mais forte. Uma integração
que pause a impressora deve reagir apenas a `confirmed_shift` e ainda aplicar
regras operacionais próprias (por exemplo, confirmação em mais frames e
verificação de saúde da câmera).

## Arquitetura

1. **ROI da mesa** — limita a análise à mesa e remove texto, timestamp e outras
   sobreposições por retângulos de exclusão.
2. **Estabilização em coordenadas da mesa** — ORB + homografia RANSAC usam uma
   faixa estática na borda da ROI. Se faltarem features, phase correlation
   corrige translação. Registros geometricamente implausíveis são rejeitados.
3. **Baseline robusto e recente** — o aquecimento valida vários frames, mas a
   mediana usa apenas os últimos frames para não criar uma peça "fantasma" em
   timelapses. Uma EMA lenta adapta o fundo; crescimento com base fixa recebe
   adaptação mais rápida.
4. **Normalização fotométrica** — ganho e offset globais do canal de luminância
   são compensados usando a faixa estática da mesa.
5. **Dois diffs** — atual × baseline mede estado deslocado; atual × anterior
   mede movimento instantâneo. Intensidade e gradientes são combinados.
6. **Objeto/massa** — componentes conectados passam por área, aspecto, extent e
   solidity. O detector procura um par de massa "desocupada/ocupada", típico de
   translação, em vez de aceitar qualquer pixel diferente.
7. **Âncora de contato** — Lucas–Kanade rastreia a faixa inferior da massa entre
   o frame anterior e o atual. O movimento da mesa ao redor da peça é estimado
   separadamente e subtraído; a decisão usa o movimento residual peça − mesa.
   O deslocamento da massa inteira contra o baseline permanece como evidência
   de persistência.
8. **Máquina de estados** — votação em janelas separa `pre_alert` de
   `confirmed_shift`; evidência transitória expira e entra em cooldown.
9. **Cortes de cena** — falhas persistentes de registro reiniciam o aquecimento
   em vez de transformar uma edição ou reposicionamento da câmera em alerta.
10. **Auditoria** — cada transição salva imagens, métricas, CSV e JSON.

Essa combinação reduz os falsos positivos mais comuns:

| Interferência | Defesa principal |
|---|---|
| Bico/eixo | baseline mediano, par ocupado/desocupado, área/forma e persistência |
| Mesa/câmera movendo | homografia da faixa estática da mesa |
| Luz/reflexo | normalização fotométrica, limiar por MAD e persistência |
| Texto/overlay | `ignore_rects` |
| Crescimento normal | EMA lenta + exigência de translação lateral coerente |
| Spaghetti/stringing | filtros de massa, extent, solidity e aspecto |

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

## Uso

```bash
piece-shift-detector video.mp4 \
  --output runs/video-01 \
  --roi-file config/roi.example.json \
  --sample-fps 10 \
  --debug-video \
  --json-lines
```

Para analisar apenas a janela próxima de 1:41:

```bash
piece-shift-detector video.mp4 \
  --output runs/minuto-101 \
  --start 90 --end 112 \
  --roi "90,110;1190,105;1240,670;55,680" \
  --ignore-rect "0,0,1280,75" \
  --ignore-rect "0,650,1280,70" \
  --debug-video
```

Configuração reproduzível do `videoteste.mp4` enviado:

```bash
piece-shift-detector videoteste.mp4 \
  --output runs/videoteste-real \
  --start 101.45 --end 102.15 \
  --sample-fps 60 \
  --roi-file config/videoteste.roi.json \
  --debug-video --json-lines
```

Resultado medido na fonte de 60 FPS:

| Estado | Frame | Tempo | Evidência principal |
|---|---:|---:|---|
| `pre_alert` | 6118 | 101,966667 s | 23,02 px residuais |
| `confirmed_shift` | 6122 | 102,033333 s | 77,65 px residuais |

Os frames imediatamente anteriores ficaram abaixo de 0,34 px de movimento
residual. Portanto, 101,966667 s é o primeiro frame do arquivo com evidência
mensurável; antecipar além dele exigiria prever o evento e aumentaria falsos
positivos. Em produção, 30–60 FPS podem ser usados por um gate leve de
pré-alerta, mantendo a análise completa em cadência menor ou em modo burst.

O aquecimento começa em `--start`. Para produção, é melhor começar antes do
evento e fornecer pelo menos alguns segundos estáveis. Em um stream contínuo,
alimente `PieceShiftDetector.process(frame, frame_index, time_seconds)`
diretamente e mantenha a instância viva.

## Saídas

```text
runs/video-01/
├── annotated.mp4
├── frame_metrics.csv
├── events.csv
├── summary.json
└── events/event_0001/
    ├── pre_alert_frame_.../
    └── confirmed_shift_frame_.../
```

Cada snapshot contém:

- `current.jpg`
- `baseline.jpg`
- `previous.jpg`
- `diff_overlay.jpg`
- `motion_flow_overlay.jpg`
- `final_bbox_overlay.jpg`
- `diff_mask.png`
- `metrics.json`

`events.csv` e `summary.json` incluem o frame/tempo em que cada estado foi
ativado, a primeira evidência que contribuiu para a votação, duração, maior
área, deslocamento máximo, movimento bruto da âncora, movimento local da mesa,
score e motivo. `summary.json` também informa `scene_resets`.

## ROI e máscara

Meça os pontos no frame original. A `bed_polygon` deve acompanhar o plano da
mesa. Exclua texto, logo, relógio e barras do player em `ignore_rects`.

```json
{
  "bed_polygon": [[90, 110], [1190, 105], [1240, 670], [55, 680]],
  "registration_polygon": null,
  "ignore_rects": [[0, 0, 1280, 75], [0, 650, 1280, 70]]
}
```

Sem `registration_polygon`, o código usa uma faixa interna da borda da mesa.
Se essa faixa tiver poucos detalhes ou for cruzada pelo eixo, forneça um
polígono contendo apenas marcações rígidas da mesa. Não use parede ou estrutura
externa se a mesa se move no vídeo: a referência precisa acompanhar a mesa.

## Calibração conservadora

Comece com os defaults e grave métricas de:

1. 10–20 minutos normais, com bico, eixo, reflexos e movimentos máximos;
2. ao menos três deslocamentos reais conhecidos;
3. variações de cor, altura e posição da peça.

Depois:

- `min_diff_threshold`: use acima do percentil 99,5 do ruído normal; aumente
  para reflexos, reduza apenas se a mudança real estiver fraca.
- `min_changed_area_px`/`ratio`: deixe acima do maior ruído isolado e abaixo de
  cerca de 25% da menor peça relevante.
- `min_pre_shift_px`: 1–2 px costuma antecipar; valores menores ficam sensíveis
  à vibração e à compressão.
- `min_confirm_shift_px`: 3,5–6 px é uma faixa conservadora em 720p. Escale com
  a resolução e com a distância câmera–mesa.
- `min_pre_anchor_shift_px`: movimento residual mínimo da base da peça para a
  votação normal; 1,2 px é útil quando há estabilização local saudável.
- `strong_pre_raw_anchor_px`: exige um salto bruto grande para liberar
  `pre_alert` imediato. O residual, massa, coerência e par ocupado/desocupado
  ainda precisam concordar.
- `strong_confirm_residual_px`: confirmação imediata somente para deslocamentos
  residuais muito fortes; o default é 12 px.
- `growth_baseline_alpha`: aumenta a adaptação apenas quando a massa cresce mas
  a âncora de contato permanece fixa.
- `pre_alert_score`: 0,42–0,52. Suba se o bico gerar pré-alertas.
- `confirmed_score`: 0,66–0,78. Para pausa automática, prefira a metade alta.
- `pre_hits`: 2 em 4 antecipa sem reagir a um frame único.
- `confirm_hits`: 3 em 7 é o default; use 4–5 para automação crítica.
- `baseline_alpha`: 0,003–0,01. Muito alto absorve deslocamento; muito baixo
  acumula crescimento e mudança lenta de luz.

Calibre **tempo e resolução juntos**. A 5 FPS, as janelas temporais representam
o dobro do tempo de 10 FPS. Não ajuste só o score: primeiro confira ROI,
estabilização, diff, par de massas e vetores nos artefatos.

## Contrato de integração

Com `--json-lines`, apenas transições são emitidas:

```json
{
  "event": "confirmed_shift",
  "frame_index": 3059,
  "time_seconds": 101.96666666666667,
  "score": 0.90,
  "displacement_px": 23.02,
  "bbox": [705, 277, 256, 264],
  "reason": "bed-contact displacement ..."
}
```

Política recomendada:

- `pre_alert`: aumentar frequência de análise, preservar buffer pré-evento e
  avisar visualmente; não pausar.
- `confirmed_shift`: alerta de alta prioridade.
- pausa automática: exigir `confirmed_shift`, registro saudável, score
  adicional (por exemplo ≥ 0,75) e confirmação por mais frames.
- falha repetida de registro: marcar câmera/visão como degradada; nunca tratar
  ausência de detecção como segurança.

## Limitações

- O primeiro baseline precisa representar uma peça ainda estável.
- Oclusão quase total pelo cabeçote pode atrasar a confirmação.
- Peça lisa, sem textura e com cor muito próxima da mesa reduz o optical flow.
- Movimento puramente vertical na direção da câmera pode parecer mudança de
  escala; a v2 prioriza translação no plano da mesa.
- Sem calibração física da câmera, o deslocamento é em pixels. Uma homografia
  métrica da mesa pode convertê-lo para milímetros.
- O detector não substitui supervisão, firmware seguro ou proteção térmica.

## Testes

```bash
pip install -e ".[dev]"
pytest -q
```

Os quatro testes sintéticos cobrem deslocamento real, vibração global, variação
de luz, passagem transitória do bico, crescimento vertical com base fixa e
corte brusco de cena. O vídeo real foi validado separadamente, sem ser
adicionado ao repositório: todas as janelas anteriores a 101,95 s terminaram
sem alerta; o evento real gerou os dois níveis nos tempos documentados acima.
