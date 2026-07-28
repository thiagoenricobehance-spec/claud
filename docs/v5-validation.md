# Validação v5

Data: 2026-07-28.

Os binários dos vídeos não são distribuídos. SHA-256, metadados, ROI,
configuração e resultados ficam nos artefatos de cada execução.

## Evidência observada

- 6/6 deslocamentos físicos independentes confirmados;
- 6/6 janelas negativas independentes sem evento;
- 18/18 variantes adversas aprovadas;
- 33 testes unitários/de integração;
- lint limpo e wheel verificada no CI para Python 3.10–3.12.

| Caso positivo | `pre_alert` | `confirmed_shift` |
|---|---:|---:|
| Peça roxa | 2,266667 s | 2,333333 s |
| Torre/colapso | 32,966667 s | 33,000000 s |
| Peça azul | 101,966667 s | 102,000000 s |
| Disco branco | 166,516667 s | 166,550000 s |
| Luz vermelha | 178,300000 s | 178,333333 s |
| Peça prata | 216,266667 s | 216,300000 s |

Latência observada sobre os onsets anotados:

- `pre_alert` p95: 66,7 ms;
- `confirmed_shift` p95: 100 ms.

Negativos:

- três cenários de spaghetti/falha deformável com footprint fixo;
- duas janelas normais;
- um corte de cena.

Perfis metamórficos:

- `camera_jitter`;
- `bed_perspective`;
- `light_flicker`;
- `red_cast`;
- `blur_compression`;
- `combined_conservative`.

Esses perfis preservam os labels do vídeo e não são observações independentes.

## Problemas encontrados e corrigidos

1. Flicker reiniciava o registro: erro geométrico passou a usar normalização
   fotométrica robusta.
2. Homografia sobreajustava uma cena: seleção recebeu penalidade por
   complexidade e prefere afim quando a qualidade é equivalente.
3. A mesma falha podia gerar dois eventos: `confirmed_shift` passou a ficar
   enclavado até reset/fim do job.
4. Contorno fragmentado trocava de track: identidade calibrada por
   `part_seed_index` passou a participar da associação.
5. Optical flow era recalculado por contorno: o campo LK agora é calculado uma
   vez por frame e recortado para massa, âncora e mesa.
6. Vídeo vertical escapava do limite por largura: a resolução de trabalho
   passou a ser limitada também pela diagonal.
7. Golden timestamp tratava detecção mais cedo como regressão: os manifests
   agora usam onset físico e janelas aceitáveis.

## Resultado estatístico atual

O ponto observado é 100% de sensibilidade e zero falso alerta, mas a amostra é
pequena:

- positivos independentes: 6;
- negativos independentes: 6;
- exposição negativa: aproximadamente 31,9 s;
- limite inferior Wilson 95% da sensibilidade: 60,97%;
- limite superior de falsos alertas/hora é alto devido à exposição curta.
- disponibilidade visual pós-armamento: 97,54%;
- menor razão capacidade/cadência normal: 1,108×.

Portanto a build é um candidato de engenharia industrial, mas está
`NOT QUALIFIED` para implantação industrial pelo policy de exemplo. Esse
resultado é intencional e não deve ser contornado ajustando o policy depois de
ver os dados.

O gate de capacidade do alerta auxiliar passou; disponibilidade e confiança de
campo ainda não. O relatório completo está em
`docs/v5-qualification-result.json`.

## Limitações do material

- O anexo chamado `video peca azul gravacao normal.mp3` é um contêiner M4A com
  somente áudio AAC; não contém frames e não entrou na validação.
- O vídeo longo apresenta NAL inválido/arquivo parcial perto do final. Os
  eventos rotulados anteriores foram decodificados; produção deve usar
  watchdog/reconexão e rejeitar intervalos offline incompletos.
- Não há horas suficientes de impressões normais, peças transparentes/lisas,
  oclusões reais ou diversidade de câmeras para estimar falso alerta de campo.

## Reprodução

```bash
python scripts/validate_video_regression.py \
  /caminho/videoteste.mp4 \
  --manifest config/videoteste.regression.json \
  --output runs/v5-long

python scripts/validate_video_regression.py \
  /caminho/videoplayback.mp4 \
  --manifest config/videoplayback.regression.json \
  --stress-profiles \
none,camera_jitter,bed_perspective,light_flicker,red_cast,blur_compression,combined_conservative \
  --output runs/v5-stress

python scripts/build_qualification_report.py \
  runs/v5-long/regression_report.json \
  runs/v5-stress/regression_report.json \
  --output runs/v5-qualification.json
```
