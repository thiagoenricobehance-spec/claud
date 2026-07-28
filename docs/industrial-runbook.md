# Runbook de implantação industrial

Este runbook é obrigatório para cada combinação impressora + câmera + posição
da câmera. Uma configuração validada não é automaticamente transferível para
outra instalação.

## 1. Estados e autoridade

| Estado | Produto | Autoridade |
|---|---|---|
| `warming_up` | “supervisão iniciando” | nenhum alerta físico |
| `healthy` | supervisão disponível | decisões temporais liberadas |
| `degraded` | aviso de cobertura | confirmação/pausa bloqueadas |
| `lost` | alarme de supervisão | confirmação/pausa bloqueadas |
| `pre_alert` | preservar vídeo e inspecionar | nunca pausar |
| `confirmed_shift` | alerta físico enclavado | alerta crítico |
| `auto_pause_eligible` | pedido de pausa idempotente | somente policy temporal |

YOLO não possui autoridade para produzir `confirmed_shift` nem
`auto_pause_eligible`.

## 2. Comissionamento por câmera

1. Fixe câmera, foco, exposição e orientação. Desabilite autofocus instável
   quando o hardware permitir.
2. Desenhe `bed_polygon` apenas no plano útil da mesa.
3. Defina pelo menos três `registration_polygons` texturizados e separados:
   esquerda, direita e fundo/frente. Não inclua peça, cabeçote ou chassi se a
   mesa se move em relação a ele.
4. Remova timestamp, logo e UI com `ignore_rects`.
5. Obtenha `part_seed_polygons` do fatiador/calibração. Inclua o footprint e a
   banda inferior, não só o topo.
6. Opcionalmente calibre pixels para milímetros com quatro ou mais pontos.
7. Valide `roi_preview.jpg` e `roi_diagnostics.json` manualmente.
8. Grave impressão normal representativa e execute `--calibrate-normal`.
9. Congele e versione ROI/config por `profile_id`; não edite thresholds
   silenciosamente em produção.

## 3. Dados de qualificação

Mínimo recomendado pelo policy fornecido:

| Gate | Positivos | Horas negativas | Uso |
|---|---:|---:|---|
| `auxiliary_alert` | 50 | 200 h | alerta humano/app |
| `automatic_pause` | 200 | 2.000 h | pausa sem revisão |

Distribua positivos por:

- cor clara/escura/vermelha/metálica/transparente;
- peça pequena/grande, baixa/alta e múltiplas peças;
- posições centrais e cantos;
- mesa móvel e fixa;
- câmera landscape/portrait, boa/ruim;
- luz diurna/noturna/vermelha e reflexos;
- deslocamento gradual, salto, rotação e queda.

Negativos devem incluir:

- jobs completos normais;
- spaghetti, stringing, warping e blobs sem movimento do footprint;
- crescimento, troca de camada e vibração;
- movimento de bico/eixo/cama;
- queda de FPS, reconexão, frames repetidos e corrupção;
- limpeza/manutenção apenas fora de jobs armados.

Separe treino/calibração, desenvolvimento e qualificação final por job. Não
ajuste thresholds usando a base final.

## 4. Rollout

1. `shadow`: registrar, sem notificar operador.
2. `auxiliary`: mostrar pre-alert/confirmado, sem pausar.
3. `assisted pause`: operador confirma a pausa.
4. `automatic pause`: somente após gate específico aprovado e revisão de
   risco.

Cada estágio precisa de janela definida, critérios de rollback e relatório de
incidentes.

## 5. Runtime

Use `RealtimeShiftService`, uma instância por câmera/job:

- capture/gate nunca deve bloquear na análise pesada;
- buffer é `latest-frame`, sem backlog;
- timestamps devem ser monotônicos;
- gap maior que `stream_gap_warning_seconds` gera métrica/aviso;
- reinício exige warm-up novo;
- `confirmed_shift` fica enclavado até reset explícito/fim do job;
- pause request deve usar `event_id` como chave idempotente;
- timeout, retry e confirmação do firmware pertencem ao app, não ao detector.

Métricas mínimas:

- input FPS e gate FPS;
- análise FPS e capacity ratio;
- frames descartados por cadência e por staleness;
- latência ponta a ponta p50/p95/máxima;
- disponibilidade visual pós-armamento;
- resets de cena e gaps;
- pre-alerts, confirmados e pausas elegíveis;
- falsos alertas por hora após adjudicação.

## 6. Fusão com YOLO26

Mantenha tópicos/eventos separados:

- `print_fault.yolo`;
- `physical_shift.temporal`;
- `vision_health.temporal`;
- `pause_request.product`.

`SafetyFusion` pode aumentar severidade quando os dois detectores concordam,
mas a expressão booleana de pausa não contém score/label YOLO. Isso preserva
independência e evita que um falso positivo de spaghetti seja reinterpretado
como peça solta.

## 7. Incidente e auditoria

Para cada alerta preserve:

- vídeo bruto antes/depois;
- SHA-256 do input ou identificador imutável do stream;
- config/ROI e hashes;
- versões do detector/YOLO/app;
- frame, baseline, anterior, diff, flow, bbox e métricas;
- saúde visual, patches, qualidade e watchdog;
- ação do app/operador/firmware;
- adjudicação final e causa raiz.

Um falso negativo ou pausa indevida vira caso permanente de regressão. Nunca
apague um caso difícil porque ele reduz a métrica.

## 8. Rollback

Faça rollback quando:

- `vision_availability` cai abaixo do SLO;
- capacity ratio fica abaixo de 1 por carga sustentada;
- há pausa indevida;
- câmera/iluminação/mesa mudam sem novo comissionamento;
- versão nova falha qualquer golden case.

Rollback de modelo/código não reutiliza baseline em memória da versão anterior.
