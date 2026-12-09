# Detecção Embarcada de Anomalias em Data Centers por Fusão de Dados Ambientais e Acústicos

**Desenvolvimento e Avaliação de um Artefato TinyML**

Repositório de replicação da dissertação de mestrado de **Júlio César da Silva**, Master of Science in Artificial Intelligence, AGTU University (Florida, EUA), sob orientação do **Prof. Dr. William Aparecido Celestino Lopes** (2026).

<p align="center">
  <img src="hardware/prototipo.jpg" alt="Protótipo do nó TinyML: Arduino Nano 33 BLE Sense, BME280, microSD, display OLED, LEDs, buzzer e ESP8266 montados em protoboard" width="360">
  <br>
  <sub><b>Protótipo do nó TinyML</b> (Figura 7 da dissertação). Esquemático das ligações: <a href="hardware/Figura8.png">Figura 8</a>.</sub>
</p>

O artefato classifica o estado de um ambiente de data center em quatro classes (**Normal, Atenção, Crítico e Falha**) diretamente em um microcontrolador ARM Cortex-M4 (Arduino Nano 33 BLE Sense). Ele combina, por fusão tardia, um ramo **LSTM** para as séries de temperatura, umidade e pressão (BME280) e um ramo **CNN 2D** para espectrogramas log-mel do áudio do microfone embarcado. Uma camada orientada a MLOps faz telemetria, dashboard e alertas por e-mail e Telegram.

> **Natureza dos dados.** A avaliação quantitativa da classificação usa **sessões sintéticas** (SIM001 a SIM009), compostas a partir dos datasets públicos MIMII e Bristol segundo o protocolo da seção 3.3.1 da dissertação. Elas **não são medições feitas no nó nem em um data center em operação**. As medições do protótipo físico verificam a execução embarcada, a latência, a memória, a sinalização e a comunicação.

---

## Principais resultados

### Classificação: sessões de teste intocadas (SIM007 a SIM009, modelos v3)

Geradas **depois do congelamento dos modelos**, com nova semente (2027) e a partição de teste dos datasets, e avaliadas **uma única vez**, conforme protocolo registrado antes da geração (`coleta_sim_conf/protocolo_confirmacao.json`). São 36 eventos e 5.994 decisões.

| Abordagem | Acurácia | F1-score macro | Recall Falha |
|---|---|---|---|
| **Multimodal (fusão treinada, v3)** | **92,9%** | **0,916** | **0,960** |
| Multimodal (fusão por regra) | 87,9% | 0,881 | 0,967 |
| Unimodal LSTM | 78,4% | 0,605 | 0,268 |
| Unimodal CNN | 72,9% | 0,679 | 0,693 |
| Regra de limiar térmico | 75,6% | 0,560 | 0,298 |

| Comparação (diferença de F1-score macro) | Diferença | IC 95% (bootstrap pareado) |
|---|---|---|
| Multimodal − Unimodal CNN (melhor unimodal) | 0,237 | 0,170 a 0,324 |
| Multimodal − Regra de limiar térmico | 0,355 | 0,287 a 0,421 |
| Multimodal − Fusão por regra | 0,034 | 0,010 a 0,059 |

AUC macro do multimodal: 0,984. Na sessão de teste do desenvolvimento (SIM006, fusão v2), os valores foram próximos: F1-score macro de 0,921 contra 0,673 do melhor unimodal.

### Execução embarcada (firmware v5 com a fusão v3)

| Indicador | Valor | Origem |
|---|---|---|
| Paridade placa × Python | espectrograma, CNN, LSTM e fusão iguais (fusão: 8/8 classes, erro 0,0000000) | `Teste_Inferencia_v5` com `fusao.h` v3 (Figura D1) |
| Decisão no pior caso | 191,90 ± 0,14 ms (máx. 192,17 ms; critério < 200 ms) | Bancada, 1.000 execuções |
| Decisão em operação | média de 185,8 ms; máx. 199,6 ms; 5.932 ciclos | Demonstração (fusão anterior à v3, mesma arquitetura) |
| Flash / RAM estática / arena | 240,2 KB (246.000 B) / 78,6 KB (80.480 B) / 13,4 KB | Compilação com a v3 e `arena_used_bytes()` |

Com a fusão de mesma arquitetura (36 parâmetros), a latência não depende dos pesos da camada; por isso os valores em operação da demonstração continuam válidos para a v3.

---

## Estrutura do repositório

```
Multimodais-de-Monitorizacao_v5/   firmware final (CNN int8, LSTM float32 em C, fusão densa v3; regra da Figura 5 como reserva)
Teste_Inferencia_v5/               paridade com o Python, arena e latência (Apêndice D)
Coleta_InSitu/                     firmware de coleta (áudio 16 kHz + BME280 no microSD; v2 aceita m/x pelo Monitor Serial)
firmware_v5/                       arquivos .h exportados pelo notebook 05b
secrets.h.example.h                modelo de credenciais (copiar para secrets.h; o secrets.h real NÃO é versionado)
notebooks/                         preparação, treino, geração de sessões, avaliação e manifesto (ordem abaixo)
modelos/
  cnn/, cnn_v2/, cnn_v3/           CNN pré-treinada (binária), sementes, comparação float32 × int8
  lstm/                            LSTM pré-treinado, sementes e quantização
  insitu/                          primeira configuração do ajuste fino (notebook 11)
  sim/                             configuração v2 (notebook 11b) e busca_hiperparametros.csv
  sim_v3/                          configuração final v3 (notebook 11c): ramos da v2 e fusão out-of-fold; hashes_v3.json
coleta_sim/                        parâmetros, planilha de eventos, linha de base e rótulos das sessões SIM001 a SIM006
coleta_sim_conf/                   protocolo pré-registrado, parâmetros e planilha das sessões intocadas SIM007 a SIM009
resultados_sim/                    avaliação na SIM006 (v2): predições, métricas, IC e hipóteses (notebook 12)
resultados_sim_conf/               avaliação única nas sessões intocadas (v3): predições, métricas, IC e hipóteses (notebook 15)
manifesto/                         hashes SHA-256, eventos da SIM006, reprodução da Tabela 13
  origem/                          origem de cada clipe MIMII e trecho Bristol por sessão e partição
mlops/                             receptor.py (telemetria), dashboard.py (Streamlit), n8n/workflow_alertas_tinyml.json
hardware/                          foto do protótipo (Figura 7) e esquemático (Figura 8)
questionário/                      instrumento de validação qualitativa
```

---

## Requisitos

**Python (treinamento e avaliação)**
- Python 3.13, TensorFlow 2.21.0, Keras 3.13.2, NumPy, pandas, scikit-learn, soundfile, matplotlib
- Google Colab (recomendado) com cerca de 15 GB livres para o MIMII e as sessões

**Firmware**
- Arduino IDE 2.3.8, pacote *Arduino Mbed OS Nano Boards* 4.6.0 (inclui a biblioteca PDM)
- Harvard_TinyMLx 1.2.4-Alpha e demais bibliotecas listadas no Apêndice B.5 da dissertação

**Hardware**
- Arduino Nano 33 BLE Sense (nRF52840, Cortex-M4, 1 MB de flash, 256 KB de RAM)
- BME280, módulo ESP8266 (firmware AT 1.3.0), microSD, display OLED, LEDs e buzzer. Componentes e ligações: Tabela 5, Figura 8 e Tabela 6

---

## Dados de origem (não incluídos)

| Dataset | Uso | Obtenção e licença |
|---|---|---|
| **MIMII Dataset** (Purohit et al., 2019), ventiladores, 6 dB | Pré-treinamento da CNN e composição do áudio das sessões | Zenodo, registro 3384388, CC BY-SA 4.0 |
| **Multi-sensor, Multi-device Smart Building Indoor Environmental Dataset** (Erol et al., 2023), Universidade de Bristol | Pré-treinamento do LSTM e base ambiental das sessões | Data in Brief / repositório da Universidade de Bristol, Non-Commercial Government Licence v2 |

Os arquivos de áudio das sessões sintéticas e as janelas rotuladas (`.npz`) não são versionados por tamanho. Eles são regenerados pelos notebooks 07b e 10 (SIM001 a SIM006, semente 2026) e 15 (SIM007 a SIM009, semente 2027).

---

## Ordem de execução

Defina a pasta base no Google Drive (`dissertacao_tinyml/`) e coloque nela os datasets de origem.

| Etapa | Notebook | Saída principal |
|---|---|---|
| 1 | `01_preparacao_mimii`, `02_preparacao_bristol` | partições 70/15/15 (MIMII por gravação; Bristol por blocos cronológicos) |
| 2 | `03_treino_cnn` (v1 a v3), `04_treino_lstm` | `modelos/cnn*/`, `modelos/lstm/` |
| 3 | `07b_gerar_sessoes_sinteticas` (semente 2026), `07b_verificacao` | `coleta_sim/SIM001` a `SIM006`; `manifesto/origem/` |
| 4 | `08_verificar_sessao`, `09_linha_base_acustica` | conferência das sessões e `base.csv` |
| 5 | `10_rotular_sessoes` | `coleta_sim/rotulado/` |
| 6 | `11_finetuning_fusao`, `11b_busca_hiperparametros` | `modelos/insitu/`; configuração v2 em `modelos/sim/` |
| 7 | `12_avaliacao_H1_H2`, `14_manifesto_SIM006` | avaliação na SIM006 (v2) e `manifesto/` |
| 8 | `11c_fusao_out_of_fold` | fusão v3 em `modelos/sim_v3/` (promovida para `modelos/sim/` antes das etapas 9 e 10) |
| 9 | `15_sessoes_confirmacao` | sessões intocadas SIM007 a SIM009 e avaliação única (`resultados_sim_conf/`) |
| 10 | `05b_exportar_firmware_v5_fusao_v3` | arquivos `.h` do firmware com a v3 (confere os hashes e que só `fusao.h` e `vetores_teste.h` mudam) |

Os notebooks `05b_exportar_firmware_v5` (exportação com a v2), `06`, `07` e `13` geram a exportação anterior, as figuras e o áudio de fundo da demonstração, sem novo treino. A relação completa de arquivos está na Tabela C1 (Apêndice C).

**Firmware:** abra `Multimodais-de-Monitorizacao_v5/Multimodais-de-Monitorizacao_v5.ino`, copie `secrets.h.example.h` para `secrets.h` na mesma pasta, preencha as credenciais da rede e compile para o Nano 33 BLE Sense. Ao instalar em um novo ambiente, calibre a linha de base acústica com o comando `CAL` pelo Monitor Serial (cerca de 5 min de operação normal). Para verificar paridade e latência, carregue `Teste_Inferencia_v5.ino`, envie Enter no Monitor Serial e acompanhe o resumo (Apêndice D, Figura D1).

---

## Reprodutibilidade

**Sessões de desenvolvimento (SIM001 a SIM006)**
- Geração pelo notebook 07b, semente 2026; cada partição usa só a partição correspondente do MIMII e do Bristol.
- A regeneração produziu **361 de 361 arquivos idênticos** (SHA-256) às sessões usadas na dissertação. Nenhuma gravação ou trecho foi usado fora da sua partição nem compartilhado entre treino, validação e teste.
- Dentro de cada sessão, os clipes do MIMII são reutilizados com início e ganho aleatórios (na SIM006, em média 14,9 usos por clipe normal e 9,0 por clipe anômalo).

**Seleção dos modelos (somente na validação, SIM005)**
- v2 (notebook 11b): taxa da CNN 3 × 10⁻⁴; ponderação das classes inversa; 4.000 janelas normais por sessão; ponderação da fusão pela raiz; δ = 0,75 no viés da classe Normal.
- v3 (notebook 11c): mesmos ramos da v2; fusão treinada com predições *out-of-fold* (deixando uma sessão de treino de fora por vez, SIM001 a SIM004); ponderação inversa; δ = 1,0. Na validação: acurácia de 93,6%, F1-score macro de 0,922 e erro esperado de calibração de 0,031 para 0,004.

**Sessões intocadas (SIM007 a SIM009)**
- Protocolo registrado em 27/11/2026, às 20:29:43, com os hashes SHA-256 dos modelos v3 (`modelos/sim_v3/hashes_v3.json`); avaliação única às 20:46:41.
- Gerador, rotulação e avaliação com o código dos notebooks 07b, 10 e 12 sem alteração; semente 2027; partição de teste do MIMII e bloco de teste do Bristol.

**Avaliação:** bootstrap pareado por grupos de eventos e trechos entre eventos, 2.000 reamostragens, semente 0, método percentil.

---

## Segurança e privacidade

- `secrets.h`, credenciais de Wi-Fi, token do Telegram e senha de app do Gmail **não são versionados** (ver `.gitignore`). As credenciais de alerta ficam apenas no n8n.
- O questionário de validação é publicado como instrumento. Dados que identifiquem os participantes não fazem parte do repositório.

---

## Como citar

```
SILVA, Júlio César da. Detecção Embarcada de Anomalias em Data Centers por Fusão de Dados
Ambientais e Acústicos: Desenvolvimento e Avaliação de um Artefato TinyML. 2026.
Dissertação (Master of Science in Artificial Intelligence) – AGTU University, Florida, 2026.
```

## Licença

| Conteúdo | Licença |
|---|---|
| Código-fonte (firmware, notebooks, receptor, dashboard e scripts) | MIT (arquivo [`LICENSE`](LICENSE)) |
| Textos, figuras, esquemáticos e questionário | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/deed.pt-br) |
| Modelos treinados e dados derivados (manifesto, predições, rótulos) | Sujeitos às licenças dos datasets de origem; uso **não comercial** |

Os modelos e os dados derivados foram produzidos a partir do MIMII (CC BY-SA 4.0) e do conjunto de Bristol (Non-Commercial Government Licence v2). Por isso, seguem as condições dessas licenças: atribuição aos autores originais, compartilhamento pela mesma licença no caso do MIMII e vedação de uso comercial no caso do Bristol. Os datasets de origem não são redistribuídos neste repositório.
