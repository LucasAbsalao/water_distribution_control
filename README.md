# Automação Inteligente — Identificação de Sistemas e Controle por Neuroevolução

Este documento descreve em detalhes a arquitetura, o pipeline de dados, os modelos de aprendizado de máquina e a integração em tempo real com a planta física (ESP32) do projeto de controle de distribuição de água.

---

## 1. Visão Geral do Sistema

A planta física consiste em um **reservatório central** com uma **bomba d'água** (controlada por PWM de `0` a `255`) que distribui água para **4 tanques receptores** através de **4 válvulas solenoides** independentes (`valve_1` a `valve_4`). A água dos tanques retorna continuamente ao reservatório central (drenagem/reciclagem).

O sistema possui sensores que enviam telemetria a aproximadamente **2 Hz (`dt ≈ 0,5 s`)**:
- **Atuadores (entradas de controle):** `water_pump` (`0–255`), `valve_1..4` (`0` ou `1`).
- **Sensores de fluxo (saídas contínuas):** `flux_main`, `flux_1..4` (pulsos por intervalo).
- **Sensores de nível (saídas binárias):** `level_main`, `level_1..4` (`0` = vazio, `1` = cheio).

O projeto é dividido em **3 grandes etapas**:
1. **Identificação de Sistemas (Gêmeo Digital):** Redes neurais recorrentes (`TimeSeriesGRU`) treinadas nos dados reais da planta para prever os fluxos e níveis futuros a partir do histórico de comandos.
2. **Controle por Neuroevolução (Evolution Strategies):** Otimização de uma rede controladora (`MLP_control`) dentro do gêmeo digital para maximizar o tempo em que os 4 tanques permanecem cheios.
3. **Execução em Tempo Real (`tcp.py`):** Ponte TCP + interface web que recebe a telemetria da ESP32 e envia os comandos do controlador treinado em malha fechada.

```mermaid
flowchart LR
    ESP["ESP32 / Planta Física"] -- "Telemetria TCP (2 Hz)" --> Data["Dataset ADAPTATIVO (3 sessões)"]
    Data --> Prep["Pré-processamento + Block Split"]
    Prep --> FluxGRU["TimeSeriesGRU (Fluxo - MSE)"]
    Prep --> LevelGRU["TimeSeriesGRU (Nível - BCE + Thresholds)"]
    FluxGRU --> Sim["system_step (Gêmeo Digital)"]
    LevelGRU --> Sim
    Sim <--> ES["Neuroevolução (ES) -> MLP_control"]
    ES -- "best_control_model.pth" --> TCP["tcp.py (Interface Web + TCP)"]
    TCP -- "Comandos PWM + Válvulas" --> ESP
    ESP -- "Telemetria em tempo real" --> TCP
```

---

## 2. Estrutura do Repositório

| Arquivo / Pasta | Função |
|---|---|
| `src/automacao_inteligente/data.py` | Limpeza, cálculo de `dt` por sessão, divisão estratificada por blocos contíguos, normalização (`MinMaxScaler`) e `Dataset` de séries temporais. |
| `src/automacao_inteligente/model.py` | Definição das arquiteturas PyTorch: `TimeSeriesGRU`, `TimeSeriesLSTM`, `MLP` e `MLP_control`. |
| `src/automacao_inteligente/main.py` | Treinamento desacoplado dos modelos de Fluxo e Nível, ajuste de limiares na validação, geração de métricas e curvas de perda. |
| `src/automacao_inteligente/controle_neuroevo.py` | Implementação do algoritmo de Neuroevolução (ES) e da função `system_step` conectada aos modelos GRU. |
| `tcp.py` | Servidor TCP/HTTP para comunicação com a ESP32, testes automatizados, gravação CSV e controle em tempo real (`Activate Control`). |
| `data/logs/teste_adaptativo/` | Logs CSV coletados na planta física (3 sessões, 19.219 amostras). |
| `results/TimeSeriesGRU_<seq>_Decoupled_ADAPTATIVO/` | Checkpoints (`best_flux_model.pth`, `best_level_model.pth`), `scalers.json`, `level_thresholds.json`, `metrics.txt` e `loss_curve.png`. |
| `results/neuroevolution/` | Checkpoint do controlador evoluído (`best_control_model.pth`) e histórico (`training_summary.json`). |

---

## 3. Pipeline de Dados e Pré-processamento (`data.py`)

### 3.1 Conjunto de Dados (`ADAPTATIVO`)
Foram utilizadas **3 sessões** de coleta adaptativa totalizando **19.219 amostras** (`dt` mediano de `0,50 s`, variando de `0,0 s` a `1,046 s`):
- Sessão 0: 6.449 amostras
- Sessão 1: 3.897 amostras
- Sessão 2: 8.873 amostras

### 3.2 Decisões Críticas de Pré-processamento
1. **Manutenção das amostras com `water_pump == 0`:**
   - Filtrar `water_pump > 0` removia as fases de `drenagem` e `transicao`, criando centenas de saltos temporais artificiais (de até 18 s) e impedindo o modelo de aprender o esvaziamento dos tanques. Mantendo todas as amostras, a série permanece contínua sem lacunas.
2. **Adição do passo de tempo `dt` por sessão:**
   - `dt = elapsed_s.diff()` é calculado separadamente dentro de cada `session_id` (evitando saltos negativos entre arquivos CSV distintos) e fornecido como 6ª variável de entrada.
3. **Remoção de `level_main`:**
   - O sensor `level_main` permanece em `1` em 100% do dataset. Ele foi removido das saídas de classificação e das métricas globais para não mascarar o desempenho real nos 4 tanques (`level_1..4`).
4. **Normalização sem vazamento (`MinMaxScaler`):**
   - Dois scalers independentes são ajustados **exclusivamente no conjunto de treino**:
     - `input_scaler`: normaliza `water_pump` (`[0, 255]`) e `dt` (`[0, 1.046]`).
     - `flux_scaler`: normaliza `flux_main` (`[0, 25]`) e `flux_1..4` (`[0, 13]`, `[0, 12]`, `[0, 12]`, `[0, 12]`).
   - As válvulas (`valve_1..4`) já são binárias (`0` ou `1`). Os limites são salvos em `scalers.json` para uso idêntico na inferência.

### 3.3 Divisão Estratificada por Blocos Contíguos (`generate_train_val_test`)
Como os eventos de tanque cheio são desbalanceados (~5,6% a ~16% positivos) e concentrados em períodos específicos dos experimentos, um corte cronológico simples (80/20) deixava tanques sem nenhum exemplo positivo no teste (por exemplo, `level_3` com 0 positivos).

Para resolver isso sem vazar janelas temporais entre treino, validação e teste:
1. Cada sessão é particionada proporcionalmente em **blocos contíguos** (~15 blocos no total), com cortes ajustados às fronteiras da coluna `caso` (nunca dividindo um caso ao meio nem cruzando fronteiras entre sessões).
2. O algoritmo `_select_stratified_blocks` avalia todas as combinações de 3 blocos para **Teste** (~20%) e 3 blocos para **Validação** (~20%), escolhendo as combinações que minimizam a diferença para a taxa global de positivos de `level_1..4` (com penalidade forte caso algum tanque fique sem positivos). Os 9 blocos restantes (~60%) formam o **Treino**.
3. No `CSVDatasetTimeSeries`, as janelas deslizantes de tamanho `seq_len` são construídas **estritamente dentro de cada `block_id`**, garantindo que nenhuma janela atravesse fronteiras entre blocos não adjacentes.

Distribuição resultante dos sensores de nível:
- **Treino** (`11.622` amostras): `level_1` = 15,5% | `level_2` = 5,7% | `level_3` = 6,2% | `level_4` = 12,4%
- **Validação** (`3.850` amostras): `level_1` = 16,2% | `level_2` = 5,6% | `level_3` = 7,1% | `level_4` = 13,0%
- **Teste** (`3.747` amostras): `level_1` = 15,9% | `level_2` = 6,1% | `level_3` = 5,7% | `level_4` = 12,8%

---

## 4. Módulo de Identificação de Sistemas (`model.py` e `main.py`)

### 4.1 Arquitetura Desacoplada (`TimeSeriesGRU`)
Em testes iniciais com uma única rede multi-tarefa (prevendo fluxo e nível juntos), a perda de classificação ponderada (`BCEWithLogitsLoss`, ordem `~0,3–0,5`) dominava a perda de regressão de fluxo (`MSELoss`, ordem `~0,005`), fazendo o modelo sofrer overfitting na época 2–3 e degradando drasticamente a previsão de fluxo.

A solução adotada foi **desacoplar o problema em dois modelos independentes**, ambos baseados em uma **GRU simples de 1 camada**:

| Hiperparâmetro | Modelo de Fluxo | Modelo de Nível |
|---|---|---|
| Classe | `TimeSeriesGRU` | `TimeSeriesGRU` |
| Entradas (`input_size = 6`) | `water_pump`, `valve_1..4`, `dt` | `water_pump`, `valve_1..4`, `dt` |
| Saídas (`output_size`) | `5` (`flux_main`, `flux_1..4`) | `4` (`level_1..4`, logits) |
| Camadas / Estado oculto | `num_layers = 1`, `hidden_size = 32` | `num_layers = 1`, `hidden_size = 32` |
| Dropout pós-GRU | `0.3` | `0.3` |
| Alinhamento temporal | `last_only = True` (prevê apenas o último passo `t` da janela) | `last_only = True` |
| Função de perda | `MSELoss()` | `BCEWithLogitsLoss(pos_weight=sqrt(neg/pos))` |
| Otimizador / Regularização | `AdamW(lr=1e-3, weight_decay=1e-3)`, `clip_grad_norm_(1.0)` | `AdamW(lr=1e-3, weight_decay=1e-3)`, `clip_grad_norm_(1.0)` |
| Scheduler / Early Stopping | `ReduceLROnPlateau(factor=0.5, patience=5)`, parada com `patience=15` na validação | Idem |

### 4.2 Ajuste de Limiares por Tanque (Threshold Tuning)
Como o `pos_weight = sqrt(neg / pos)` desloca as probabilidades previstas pela sigmoide para cima, usar um limiar fixo de `0,5` gera muitos falsos positivos ou baixa revocação dependendo do tanque.

Após selecionar o melhor checkpoint de validação (`best_level_model.pth`), a função `tune_level_thresholds` faz uma varredura de limiares de `0,05` a `0,95` (passo `0,01`) **no conjunto de validação**, escolhendo separadamente para cada tanque (`level_1..4`) o limiar que maximiza o **F1-score**. Os limiares encontrados são congelados, salvos em `level_thresholds.json` e aplicados no conjunto de teste e na simulação.

### 4.3 Resultados Experimentais (Teste)
Comparação dos modelos GRU de 1 camada para diferentes comprimentos de janela (`seq_len`, considerando `dt ≈ 0,5 s`):

| `seq_len` (~janela) | Fluxo MSE | Nível (1–4) F1 | Nível (1–4) PR-AUC | `level_1` F1 | `level_2` F1 | `level_3` F1 | `level_4` F1 |
|---:|---:|---:|---:|---:|---:|---:|---:|
| **10** (~5 s) | 0,420 | 0,494 | 0,501 | 0,446 | 0,450 | 0,511 | 0,544 |
| **20** (~10 s) | 0,411 | 0,614 | 0,642 | 0,646 | 0,514 | 0,665 | 0,592 |
| **50** (~25 s) | **0,407** | 0,730 | 0,850 | **0,841** | 0,323 | 0,813 | **0,671** |
| **70** (~35 s) | **0,408** | **0,769** | **0,854** | 0,822 | **0,699** | **0,912** | 0,660 |
| **100** (~50 s) | 0,453 | 0,686 | 0,775 | 0,768 | 0,541 | 0,790 | 0,610 |

**Análise física dos resultados:**
- O **fluxo** reage quase instantaneamente à bomba e às válvulas, por isso mesmo `seq_len=10` já obtém `MSE = 0,420` (com erros por canal `flux_1..4` entre `0,18` e `0,23`).
- O **nível dos tanques** é o resultado da integral de enchimento menos drenagem ao longo de dezenas de segundos. Por isso, janelas curtas (`seq_len=10`, ~5 s) não capturam o enchimento completo (`F1 = 0,494`), enquanto **`seq_len=70` (~35 s)** acompanha a dinâmica física e atinge **F1 global = `0,769`** e **PR-AUC = `0,854`** (com `level_3` em `0,912` F1 / `0,970` PR-AUC).

### 4.4 Latência de Inferência (Fluxo + Nível)
Benchmark medido com `torch.inference_mode()` para os dois modelos combinados:

| `seq_len` | CPU (`batch=1`) | CUDA (`batch=1`) | CUDA (`batch=64`) |
|---:|---:|---:|---:|
| **10** | 0,24 ms | 0,14 ms | 0,17 ms |
| **20** | 0,37 ms | 0,14 ms | 0,18 ms |
| **50** | 0,92 ms | 0,15 ms | 0,17 ms |
| **70** | 1,39 ms | 0,15 ms | 0,18 ms |
| **100** | 1,66 ms | 0,16 ms | 0,21 ms |

Mesmo em CPU com `seq_len=70`, o tempo de inferência (`~1,4 ms`) representa **menos de 0,3%** do período de amostragem da planta (`500 ms`), sendo viável para controle em tempo real sem gargalo computacional.

---

## 5. Módulo de Controle por Neuroevolução (`controle_neuroevo.py`)

### 5.1 Integração com o Gêmeo Digital (`system_step`)
O ambiente simulado usa o modelo `seq_len=70` (`results/TimeSeriesGRU_70_Decoupled_ADAPTATIVO/`):
- A função `load_system_models` carrega em memória `best_flux_model.pth`, `best_level_model.pth`, `scalers.json` e `level_thresholds.json`.
- A cada passo `t`, `system_step(action, history)` monta a janela `(1, 70, 6)` com os últimos `69` passos do histórico (preenchidos com zeros no início do episódio) mais a ação atual `action`, executa ambos os GRUs e retorna o próximo estado `{flux1..4, level1..4}` já desnormalizado e binarizado pelos limiares validados.

### 5.2 Rede Controladora (`MLP_control`)
A política de controle é uma rede feedforward (`MLP_control`) definida em `model.py`:
- **Entrada (`8` features):** `[flux1/13, flux2/13, flux3/13, flux4/13, level1, level2, level3, level4]` no instante atual `t`.
- **Camadas ocultas:** `Linear(8, 30) -> ReLU -> Linear(30, 30) -> ReLU -> Linear(30, 5)` (total de 1.355 parâmetros).
- **Decodificação da saída (`decode_action`):**
  - Saída `0`: `pump_strength = round(sigmoid(raw[0]) * 255)` (inteiro em `0..255`).
  - Saídas `1..4`: `valve_i = (raw[i] >= 0.0)` (booleano).

### 5.3 Algoritmo Evolution Strategies (ES)
O treinamento dos pesos $\theta$ da `MLP_control` segue o algoritmo de Estratégias Evolutivas com **amostragem espelhada (mirrored sampling)** e **fitness shaping por ranking**:
1. A cada geração, sorteiam-se $n$ vetores de ruído gaussiano $\epsilon_1, \dots, \epsilon_n \sim \mathcal{N}(0, I)$, formando uma população simétrica de $2n$ candidatos: $\theta + \sigma \epsilon_j$ e $\theta - \sigma \epsilon_j$.
2. Cada candidato é avaliado por um horizonte de `horizon` passos a partir do estado inicial zero, acumulando a aptidão (fitness):
   $$F = \sum_{t=1}^{H} \left( \sum_{i=1}^{4} \text{level}_i(t) - w_{\text{pump}} \cdot \text{pump}(t) \right)$$
   *(maximizando a permanência dos 4 tanques cheios).*
3. Os candidatos são ordenados por aptidão (`rank_j` de $1$ a $2n$) e recebem pesos logarítmicos normalizados:
   $$f(F_j) = \frac{\max(0, \ln(n+1) - \ln(\text{rank}_j))}{\sum_{l=1}^{2n} \max(0, \ln(n+1) - \ln(\text{rank}_l))}$$
4. O vetor de parâmetros é atualizado por $\theta \leftarrow \theta + \frac{\alpha}{n \sigma} \sum_{j=1}^{2n} f(F_j)\,\epsilon_j$.
5. **Elitismo:** o melhor conjunto de pesos encontrado ao longo de todas as gerações é salvo em `results/neuroevolution/best_control_model.pth` junto com o resumo em `results/neuroevolution/training_summary.json`.

---

## 6. Comunicação TCP com ESP32 e Controle em Tempo Real (`tcp.py`)

O arquivo `tcp.py` implementa a ponte entre o computador e a ESP32, além de uma interface web local (`http://127.0.0.1:8000`):

- **Protocolo TCP (porta `3333`):** pacotes binários de tamanho fixo (`<15I`, 60 bytes — 15 inteiros `uint32` little-endian) contendo os 5 atuadores e os 10 sensores na ordem definida em `DEVICE_NAMES`.
- **Botão "Activate Control" (`POST /api/control`):**
  - Ao ativar, carrega `results/neuroevolution/best_control_model.pth` e `training_summary.json`.
  - A cada pacote de telemetria recebido da ESP32 (~2 Hz), transforma `flux_1..4` e `level_1..4` em entrada da `MLP_control`, decodifica `(water_pump, valve_1..4)` e envia imediatamente o comando de volta à ESP32.
- **Segurança de Hardware:**
  - **Proteção contra bomba travada (`is_valid_combination`):** se o controlador solicitar `water_pump > 0` com todas as 4 válvulas fechadas, a bomba é forçada para `0`.
  - **Exclusão mútua:** enquanto o controle neuroevolutivo está ativo, os controles manuais e os testes automáticos ficam bloqueados.
  - **Parada segura:** ao clicar em **Deactivate Control** (ou encerrar o servidor), é enviado automaticamente o pacote `(0, 0, 0, 0, 0)` desligando a bomba e fechando todas as válvulas.

---

## 7. Como Executar

A partir da raiz do repositório (usando o ambiente virtual `.venv` ou `uv run`):

```bash
# 1. Treinar os modelos de identificação de sistemas (Fluxo e Nível)
.venv/bin/python -m automacao_inteligente.main

# 2. Treinar o controlador por neuroevolução no gêmeo digital
.venv/bin/python -m automacao_inteligente.controle_neuroevo

# 3. Iniciar a interface web e ponte TCP com a ESP32 (http://127.0.0.1:8000)
.venv/bin/python tcp.py
```
