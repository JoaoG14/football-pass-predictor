# Previsão do próximo passe no futebol

[English](README.md) · **Português (Brasil)**

A partir das imagens de uma transmissão de futebol, o sistema estima quem vai receber o próximo passe. Ele rastreia os jogadores e a bola, converte suas posições em coordenadas de um campo de 105 m × 68 m e combina dois modelos, **LightGBM e Set-Attention Transformer**. O vídeo final mostra as opções de passe sobre o gramado e, ao lado, um radar tático 2D sincronizado.

Nos testes com dados de rastreamento limitados ao campo de visão da câmera, o destinatário do passe foi a primeira opção do modelo em **61,96%** dos lances e ficou entre as três primeiras em **93,10%**.

| Top-1 | Top-3 | Erro de calibração (ECE) | Inferência dos modelos | Erro de projeção no campo | Trocas indevidas de time |
|---:|---:|---:|---:|---:|---:|
| **61,96%** | **93,10%** | **0,0062** | **0,75 ms/quadro** | **0,33–0,34 m** | **0** |

![Transmissão e radar tático lado a lado com as probabilidades de passe](artifacts/demos/broadcast_split_screen_demo.gif)

<details>
<summary>Imagens em alta resolução de duas partidas</summary>

**Jogo 1 (`2e57b9_0.mp4`) · Branco x Azul**

O aviso mostra o resultado do passe e muda de posição para não encobrir a jogada.

![Resultado do passe na transmissão e no radar](artifacts/demos/broadcast_keyframe_pass.png)
![Sequência de passes com o aviso em outra posição](artifacts/demos/broadcast_keyframe_sequence.png)

**Jogo 2 (`0bfacc_0.mp4`) · Branco x Vermelho**

O sistema usa os mesmos parâmetros em outro estádio, com outro ângulo de câmera e outros uniformes.

![Previsão de passe na segunda partida](artifacts/demos/broadcast_keyframe_0bfacc.png)

</details>

---

## Arquitetura

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/architecture-dark.pt-BR.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/architecture.pt-BR.png">
    <img alt="O vídeo ou os dados de rastreamento geram um FrameState. Os modelos calculam as probabilidades de passe e o sistema as exibe no vídeo e no radar." src="docs/architecture.pt-BR.png" width="100%">
  </picture>
</p>

<p align="center">
  <sub>Abra o <a href="docs/architecture.pt-BR.excalidraw">diagrama editável</a> no <a href="https://excalidraw.com">Excalidraw</a> ou na extensão do VS Code.</sub>
</p>

### 1. Visão computacional

O [módulo de visão computacional](src/soccer_pass/cv/) processa o vídeo em duas passagens.

- **Rastreamento.** O `YOLO11m` detecta os jogadores e um segundo modelo YOLO detecta a bola. Ambos usam imagens de 1.280 px. O `BYTETracker` acompanha os jogadores entre os quadros.
- **Calibração do campo.** O `YOLOv8x-pose` identifica até 32 pontos de referência nas marcações do campo. O RANSAC estima a homografia que converte pixels em metros. Quando faltam referências, o sistema usa o fluxo óptico de Lucas-Kanade. Uma grade de 3 × 3 pontos suaviza a projeção entre quadros.
- **Times e posse de bola.** O sistema agrupa os jogadores pelas cores da camisa e do calção no espaço CIE Lab. Para evitar que o número nas costas altere a classificação, considera todo o histórico de cada jogador no trecho e procura um possível ponto de troca de identidade. Estima a velocidade por mínimos quadrados com os últimos 0,40 s de dados e usa histerese para filtrar oscilações na detecção da posse e dos passes.

### Formato comum dos dados

O [`FrameState`](src/soccer_pass/schema/) representa cada quadro em um campo de 105 m × 68 m. A origem `(0, 0)` fica no centro e o eixo `+y` aponta para a linha lateral mais distante da câmera. Tanto a análise de vídeo quanto os dados abertos da SkillCorner usam esse formato. Com `--tracks-out` e `--from-tracks`, você pode salvar e reutilizar o rastreamento em JSONL sem repetir a análise do vídeo.

### 2. Previsão do passe

O [extrator de características](src/soccer_pass/features/) orienta cada quadro para que o time com a bola ataque da esquerda para a direita. Para cada companheiro visível (`N ≥ 1`), calcula 61 características a partir do `FrameState`. Elas descrevem a geometria da jogada, o bloqueio das linhas de passe, a pressão adversária, o espaço livre, a zona do campo e a posição de cada opção em relação às demais.

O [módulo de previsão](src/soccer_pass/model/) combina as probabilidades do **LightGBM com softmax por passe** (peso 0,55) e do **Set-Attention Transformer** de duas camadas (peso 0,45) em escala logarítmica. A temperatura de calibração é `T = 0,950`.

### 3. Visualização em tela dividida

O [radar tático](src/soccer_pass/viz/) usa uma média móvel exponencial (EMA, `α = 0,26`) para suavizar as probabilidades. O cálculo recomeça assim que outro jogador assume a posse. O [compositor](src/soccer_pass/cv/compositor.py) usa a homografia inversa (`H⁻¹`) para desenhar os arcos sobre o gramado e posiciona os percentuais e avisos sem sobreposição. A cada passe, indica se o destinatário era a primeira opção, se estava entre as três mais prováveis ou se o passe foi surpreendente (`p < 15%`).

---

## Estrutura do repositório

| Caminho | Função |
|---|---|
| [`src/soccer_pass/schema/`](src/soccer_pass/schema/) | Define o `FrameState` que liga a visão computacional aos modelos de previsão. |
| [`src/soccer_pass/cv/`](src/soccer_pass/cv/) | Rastreia a bola e os jogadores, calibra o campo, identifica os times e a posse e monta o vídeo em tela dividida. |
| [`src/soccer_pass/data/`](src/soccer_pass/data/) | Baixa e lê os dados abertos da SkillCorner e separa as partidas em ordem cronológica. |
| [`src/soccer_pass/features/`](src/soccer_pass/features/) | Calcula 61 características por opção de passe, mesmo quando varia o número de jogadores visíveis. |
| [`src/soccer_pass/model/`](src/soccer_pass/model/) | Reúne os modelos de referência, o LightGBM, o Set-Attention Transformer e a função `predict_pass_options()`. |
| [`src/soccer_pass/viz/`](src/soccer_pass/viz/) | Desenha o radar 2D com `render_frame()`, suaviza as probabilidades e exporta vídeos em H.264 e GIFs. |
| [`scripts/`](scripts/) | [Processamento de vídeo](scripts/run_broadcast_pipeline.py), [download](scripts/download_data.py) e [preparação dos dados](scripts/prepare_dataset.py), [treinamento e avaliação](scripts/train_and_benchmark.py), [demonstração](scripts/render_demo.py) e [visualização do rastreamento](scripts/render_tracking_clip.py). |
| [`docs/`](docs/) | [Diagrama editável da arquitetura](docs/architecture.pt-BR.excalidraw) e imagens PNG para os temas claro e escuro. |
| [`artifacts/`](artifacts/) | [Pesos dos modelos combinados e do LightGBM isolado](artifacts/models/), [métricas e gráficos](artifacts/reports/) e [vídeos de demonstração](artifacts/demos/). |
| [`tests/`](tests/) | Testes unitários, de regressão e de integração. |

---

## Como analisar um vídeo de uma partida

Instale o `uv` e o `ffmpeg`. Na raiz do repositório, configure o ambiente com Python 3.12.

```bash
uv sync --python 3.12
```

Na primeira execução, o sistema baixa os pesos de `martinjolif/yolo-football-player-detection` e `martinjolif/yolo-football-pitch-detection` para `data/weights/`. Também baixa o detector dedicado à bola, a menos que você use `--no-ball-model`.

### Usar um vídeo local

Escolha um trecho em plano aberto e substitua `path/to/your_match_clip.mp4` pelo caminho do seu arquivo. O comando gera um MP4 e um GIF com os primeiros 16 segundos.

```bash
uv run python scripts/run_broadcast_pipeline.py \
  --video path/to/your_match_clip.mp4 \
  --start-sec 0 --duration-sec 16 \
  --out-mp4 artifacts/demos/custom_split_screen.mp4 \
  --out-gif artifacts/demos/custom_split_screen.gif
```

### Reproduzir as demonstrações

**Jogo 1 · Branco x Azul, dos 12 aos 28 segundos**

```bash
uv run python scripts/run_broadcast_pipeline.py \
  --sample-clip 2e57b9_0.mp4 --start-sec 12 --duration-sec 16 \
  --team0-name "White Kit" --team0-acronym "WHT" \
  --team1-name "Blue Kit" --team1-acronym "BLU" \
  --tracks-out data/broadcast/tracks/2e57b9_0_12_28.jsonl
```

**Jogo 2 · Branco x Vermelho, do início aos 16 segundos**

```bash
uv run python scripts/run_broadcast_pipeline.py \
  --sample-clip 0bfacc_0.mp4 --start-sec 0 --duration-sec 16 \
  --team0-name "White Kit" --team0-acronym "WHT" \
  --team1-name "Red Kit" --team1-acronym "RED" \
  --tracks-out data/broadcast/tracks/0bfacc_0_0_16.jsonl \
  --out-mp4 artifacts/demos/broadcast_split_screen_0bfacc.mp4 --no-gif
```

### Reutilizar o rastreamento

Depois de processar o primeiro jogo, use o arquivo JSONL para testar mudanças na previsão ou na visualização. A opção `--debug-overlays` exibe as linhas do campo e os 32 pontos de referência usados na calibração.

```bash
uv run python scripts/run_broadcast_pipeline.py \
  --from-tracks data/broadcast/tracks/2e57b9_0_12_28.jsonl \
  --debug-overlays --no-gif \
  --out-mp4 artifacts/demos/debug_calibration.mp4
```

### Executar os testes

```bash
uv run pytest -v
```

### Usar a API em Python

Com um `FrameState` obtido do vídeo ou dos dados de rastreamento, você pode calcular as probabilidades e desenhar o radar de um único quadro.

```python
from soccer_pass.model import predict_pass_options
from soccer_pass.viz import render_frame

# As probabilidades por jogador somam 1. Sem posse definida ou opções, o resultado é {}.
probs = predict_pass_options(frame_state)

# O radar é um array NumPy RGB do tipo uint8, com dimensões altura × largura × 3.
radar_rgb = render_frame(frame_state, probs)
```

### Reproduzir o treinamento e a avaliação offline

```bash
uv run python scripts/download_data.py --workers 4
uv run python scripts/prepare_dataset.py --lead-frames 3 --workers 6
uv run python scripts/train_and_benchmark.py
uv run python scripts/render_demo.py --duration-sec 20.0 --interp 2
```

---

## Avaliação offline em três partidas inéditas

As 19 partidas da A-League 2024/25 disponíveis na base da SkillCorner foram divididas em ordem cronológica. As 13 primeiras serviram para treino, as três seguintes para validação e as três últimas (`2015213`, `2016236` e `2017461`) para teste. Nenhuma partida aparece em mais de um conjunto.

O modelo analisa a jogada **0,30 s antes do passe**, o equivalente a três quadros a 10 quadros por segundo. O cálculo das velocidades usa apenas dados disponíveis até aquele instante. O modelo não usa as métricas pré-calculadas pela SkillCorner.

O treinamento combina exemplos de campo inteiro e exemplos limitados ao enquadramento da transmissão. Os modelos aceitam quantidades variáveis de companheiros (`N ≥ 1`) e adversários (`M ≥ 0`).

### Modelos avaliados

- **Companheiro mais próximo.** Escolhe quem está mais perto do jogador com a bola.
- **Modelo heurístico.** Usa pesos fixos para distância, abertura da linha de passe, ângulo de bloqueio dos defensores, espaço do possível destinatário e alinhamento com o movimento do jogador que tem a bola. A temperatura é calibrada no conjunto de validação.
- **LightGBM.** Agrupa as opções de cada passe e aplica softmax. O treinamento usa o gradiente exato da entropia cruzada (`p - y`) e a diagonal da matriz hessiana (`p(1-p)`).
- **Set-Attention.** Um Transformer de duas camadas processa conjuntos de tamanho variável com `key_padding_mask`. Alterar a ordem dos jogadores preserva a probabilidade atribuída a cada um.
- **Modelo combinado.** A validação definiu os pesos da combinação log-linear (0,55 para o LightGBM e 0,45 para o Set-Attention) e a temperatura (`T = 0,950`).

### Campo inteiro · 2.206 passes e 10 opções por lance

| Modelo | Top-1 | Top-3 | MRR | Log-loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Companheiro mais próximo | 23,03% | 60,15% | 0,4627 | 2,0172 | 0,8404 | 0,0055 |
| Modelo heurístico | 40,75% | 74,25% | 0,5995 | 1,7890 | 0,7598 | 0,0112 |
| LightGBM (só campo inteiro) | 55,30% | 86,63% | 0,7187 | 1,2304 | 0,5771 | 0,0042 |
| LightGBM (visibilidade mista) | 55,76% | 85,99% | 0,7200 | 1,2349 | 0,5808 | 0,0045 |
| Set-Attention | 53,90% | 86,49% | 0,7127 | 1,2514 | 0,5908 | 0,0053 |
| **LightGBM + Set-Attention** | **55,89%** | **86,94%** | **0,7253** | **1,2048** | **0,5714** | **0,0039** |

### Campo de visão da câmera · 1.580 passes e média de 5,98 opções por lance

Esta avaliação usa os dados de rastreamento da SkillCorner e considera apenas os jogadores detectados pela câmera. Para entrar na amostra, tanto o autor quanto o destinatário do passe precisam estar visíveis e deve haver pelo menos duas opções de passe.

| Modelo | Top-1 | Top-3 | MRR | Log-loss | Brier | ECE |
|---|---:|---:|---:|---:|---:|---:|
| Companheiro mais próximo | 28,73% | 74,24% | 0,5376 | 1,5961 | 0,7713 | 0,0052 |
| Modelo heurístico | 48,35% | 84,05% | 0,6742 | 1,3894 | 0,6721 | 0,0165 |
| LightGBM (só campo inteiro) | 61,01% | 91,84% | 0,7665 | 0,9956 | 0,5090 | 0,0074 |
| LightGBM (visibilidade mista) | 61,71% | 92,97% | 0,7729 | 0,9824 | 0,5053 | 0,0095 |
| Set-Attention | 61,39% | 92,34% | 0,7710 | 0,9779 | 0,5030 | 0,0086 |
| **LightGBM + Set-Attention** | **61,96%** | **93,10%** | **0,7768** | **0,9522** | **0,4919** | **0,0062** |

### O que mais pesa na previsão

As duas características que mais contribuem para o ganho do LightGBM são o menor ângulo entre um defensor e a linha de passe (`min_def_angle_to_lane`, 15,6%) e o alinhamento do passe com a direção de movimento de quem está com a bola (`angle_to_carrier_vel`, 15,3%).

Com a combinação dos modelos e o ajuste de temperatura, o erro esperado de calibração (ECE) ficou em 0,0039 no campo inteiro e 0,0062 no enquadramento da transmissão. O sistema destaca como surpreendentes os passes concluídos que tinham menos de 15% de probabilidade prevista.

![As 20 características com maior ganho no LightGBM](artifacts/reports/feature_importance.png)
![Calibração das probabilidades e distribuição dos valores atribuídos aos destinatários reais nos jogos de teste](artifacts/reports/calibration_reliability.png)

---

## Validação em vídeos de duas partidas

O sistema processou dois trechos de transmissões da Bundesliga com os mesmos pesos e parâmetros, sem ajustes por vídeo. Os jogos ocorreram em estádios diferentes, com variações de iluminação, ângulo da câmera e uniformes.

| Vídeo | Trecho | Uniformes | Quadros calibrados por pontos de referência | Erro mediano de reprojeção | Média de jogadores em campo | Bola rastreada | Trocas indevidas de time | Acertos nos passes detectados |
|---|---|---|---:|---:|---:|---:|---:|---|
| [`2e57b9_0.mp4`](artifacts/demos/broadcast_split_screen_demo.mp4) | 12–28 s | Branco x Azul | 400 / 400 | **0,33 m** | 20,8 | 98,5% | **0** | **3/3 no Top-1** (75%, 78% e 96%, de 14,8 a 25,6 m) |
| [`0bfacc_0.mp4`](artifacts/demos/broadcast_split_screen_0bfacc.mp4) | 0–16 s | Branco x Vermelho | 400 / 400 | **0,34 m** | 20,5 | 99,5% | **0** | **5/6 no Top-1 e 6/6 no Top-2** (de 32% a 98%, de 7,9 a 21,7 m) |

---

## Limitações e desempenho

1. **Zoom no meio-campo.** Com menos de quatro pontos de referência visíveis, ou com quase todos alinhados na mesma lateral, o RANSAC perde precisão. O sistema verifica a colinearidade dos pontos e a matriz jacobiana e usa o fluxo óptico de Lucas-Kanade para atualizar a homografia (`H_curr = H_prev @ H_curr_to_prev`). Se o enquadramento ficar fechado por muito tempo, o erro se acumula até as marcações voltarem à imagem.

2. **Jogadores fora do enquadramento.** Uma câmera de TV costuma mostrar de seis a nove companheiros de quem está com a bola. O modelo distribui toda a probabilidade entre os jogadores visíveis. Mesmo com o treino de visibilidade mista, ele não consegue avaliar um recuo para o goleiro ou uma inversão para o ponta do lado oposto se esses jogadores estiverem fora da imagem.

3. **Bola encoberta e passes pelo alto.** O sistema interpola falhas de rastreamento de até 0,65 s, comuns em disputas de bola. Em lançamentos rápidos, a imagem pode ficar borrada. Como a projeção considera o plano do gramado, o erro de posição por paralaxe aumenta com a altura da bola. Passes pelo alto também podem superar bloqueios que impediriam um passe rasteiro. No teste com o campo inteiro, o acerto Top-1 caiu para 28,5% nos passes de 25 m ou mais.

4. **Disputas de bola e trocas de identidade.** Para atribuir a posse, o sistema considera a proximidade dos jogadores, a velocidade relativa da bola e a posse anterior. Isso reduz as falsas recuperações em passes rápidos, mas a posse ainda pode oscilar ou ficar indefinida em disputas aéreas e bate-rebates na área. A análise do trecho completo evita que um número branco nas costas de uma camisa escura mude o time atribuído ao jogador. Também permite corrigir trocas persistentes de identificador entre adversários. Uma troca entre companheiros pode reiniciar o cálculo da velocidade.

5. **Velocidade de processamento.** Em um Mac com Apple Silicon e MPS, o processamento completo roda a cerca de 2,6 quadros por segundo com o YOLO11m e o detector de bola a 1.280 px e o YOLOv8x-pose a 640 px. Nos dois trechos, o sistema rastreou a bola em 98,5% a 99,5% dos quadros, com erro mediano de reprojeção do campo entre 0,33 e 0,34 m. Para testar mudanças mais rápido, use `--no-ball-model`. A opção desativa o detector dedicado à bola e praticamente dobra a velocidade. A previsão do passe por si só leva 0,75 ms por quadro, o equivalente a mais de 1.300 quadros por segundo.

---

## Licença

Projeto distribuído sob a [licença MIT](LICENSE).
