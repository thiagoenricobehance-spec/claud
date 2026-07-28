# Validação v4 no `videoteste.mp4`

Data da execução: 2026-07-28.

O vídeo não é distribuído com o projeto. As janelas, perfis de câmera e
expectativas ficam em `config/videoteste.regression.json`.

## Resultado

| Caso | Rota | `pre_alert` | `confirmed_shift` | Score máximo | Pausa automática |
|---|---|---:|---:|---:|---|
| Torre/colapso | `contact_loss` | 32,916667 s | 32,950000 s | 1,0000 | bloqueada |
| Peça azul | `coherent_translation` | 101,966667 s | 102,016667 s | 0,9382 | bloqueada |
| Disco branco | `contact_loss` | 166,516667 s | 166,550000 s | 0,9246 | bloqueada |
| Luz vermelha | `contact_loss` | 178,300000 s | 178,333333 s | 0,7890 | bloqueada |
| Peça prata | `contact_loss` | 216,266667 s | 216,300000 s | 0,8028 | bloqueada |

As quatro janelas negativas — spaghetti sem translação rígida, duas janelas
normais e corte de cena — produziram zero `pre_alert` e zero
`confirmed_shift`.

Resultado agregado: 9/9 casos aprovados, cinco positivos confirmados e quatro
negativos sem evento.

## Comando reproduzível

```bash
python scripts/validate_video_regression.py \
  /caminho/para/videoteste.mp4 \
  --output runs/v4-regression
```

O harness permite `roi_file` e `config_file` por caso. Isso é necessário
porque o vídeo contém câmeras, mesas e iluminação diferentes.

## Observações

- Os tempos são rótulos visuais por frame em um vídeo de 60 FPS.
- A confirmação da rota `contact_loss` exige alteração persistente do
  footprint após o primeiro salto.
- Nenhum desses cinco eventos tornou `auto_pause_eligible` verdadeiro. A rota
  abrupta é adequada para alerta auxiliar, mas não substitui evidência de
  translação de âncora para uma pausa automática.
- O arquivo fornecido apresenta avisos de decodificação perto do fim, depois
  do evento da peça prata. A janela positiva ainda foi processada e confirmada.
- Um vídeo não estima taxa de falso positivo de produção. A próxima etapa de
  validação é executar horas de impressões normais por câmera e incluir os
  falsos difíceis encontrados como novos casos negativos.
