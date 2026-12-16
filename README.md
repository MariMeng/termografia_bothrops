# TermoSeg

Ferramenta e biblioteca em Python para **segmentar e agrupar termogramas radiométricos FLIR**,
aplicada a imagens de membros inferiores de pacientes picados por serpentes do gênero *Bothrops*.

Projeto final da disciplina de **Processamento de Imagens** - Ciência da Computação, UNIR.

**Integrantes:** Mariana Feitoza Barros e Pedro Augusto Araújo de Medeiros

**Artigo de referência:** S. Krinidis e V. Chatzis, *A Robust Fuzzy Local Information C-Means
Clustering Algorithm*, IEEE Transactions on Image Processing, 19(5):1328-1337, 2010.
DOI: [10.1109/TIP.2010.2040763](https://doi.org/10.1109/TIP.2010.2040763).
O projeto reproduz o FLICM e os algoritmos com que ele é comparado (FCM e FCM com restrição
espacial), aplica todos a termogramas de pernas e avalia o resultado contra marcações manuais.

![Telas da ferramenta](docs/figuras/fig_ferramenta.png)

## O que a ferramenta faz

| Etapa | Técnicas de processamento de imagens | Módulo |
|---|---|---|
| 1. Leitura radiométrica | Decodificação do arquivo FFF da FLIR; conversão do sinal bruto em °C pela equação de Planck com correção atmosférica; recorte e alinhamento da foto visível (registro PiP) | `termoseg/flir.py` |
| 2. Segmentação da perna | Limiar global de Otsu + abertura morfológica, preenchimento de buracos e remoção de objetos pequenos; contorno ativo de Chan-Vese (versão morfológica); GrabCut | `termoseg/segmentacao.py` |
| 3. Agrupamento das temperaturas | K-means; Otsu multinível; Fuzzy C-Means (FCM); FCM com restrição espacial (FCM_S); FLICM | `termoseg/agrupamento.py` |
| 4. Medidas | Temperatura média, máxima, p95, desvio-padrão, fundo, área quente, assimetria entre pernas | `termoseg/metricas.py` |
| 5. Avaliação | Dice, IoU, Hausdorff 95%, precisão e sensibilidade contra marcações do LabelMe; ICC(2,1) e Bland-Altman das medidas térmicas | `termoseg/metricas.py`, `termoseg/labelme.py` |

A interface (`app.py`, Streamlit) permite:

- enviar uma imagem FLIR e ver o termograma e a foto alinhada;
- escolher o método de segmentação e ajustar os parâmetros (raio da abertura, área mínima,
  iterações e suavização do Chan-Vese, margem do retângulo do GrabCut);
- escolher o método de agrupamento e ajustar o número de grupos *c*, o fuzzificador *m*,
  o peso espacial α do FCM_S e a semente;
- ver a **influência de cada parâmetro** na região quente (área e Dice em relação à configuração atual);
- rodar as **15 combinações** (3 segmentações x 5 agrupamentos) numa só imagem;
- enviar a marcação manual (`.json` do LabelMe) e obter Dice, IoU, Hausdorff e o erro nas medidas;
- baixar as medidas em CSV.

## Instalação

Requer Python 3.10 ou mais recente.

```bash
cd termoseg
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

No Windows, ative o ambiente com `.venv\Scripts\activate`.

## Execução

**Interface interativa**

```bash
streamlit run app.py
```

Abra o endereço indicado no terminal (normalmente http://localhost:8501) e envie uma imagem
radiométrica FLIR (`.jpg`). Imagens comuns e capturas de tela não têm dados térmicos e são recusadas.

**Processamento em lote** (todas as imagens de uma pasta para um CSV com as medidas)

```bash
python scripts/processar_pasta.py PASTA_DAS_IMAGENS medidas.csv \
    --segmentacao "Otsu + limpeza" --agrupamento FCM_S --c 6 --alpha 0.5
```

**Validação contra marcações do LabelMe**

```bash
python scripts/validar_labelme.py PASTA_DAS_MARCACOES resultados/
```

A pasta deve ter, para cada imagem, `<nome>_foto.json` (polígonos do LabelMe feitos sobre a foto
alinhada de 640 x 480) e `<nome>_temperatura_160x120.csv` (temperaturas em °C, separador `;`).

**Como biblioteca**

```python
from termoseg import ler_flir, segmentar, agrupar, medidas_termicas

img = ler_flir("FLIR0963.jpg")
T = img["temperatura"]
perna = segmentar(T, "Otsu + limpeza", raio=2, area_minima=500)
grupos = agrupar(T, perna, "FLICM", c=6)
print(medidas_termicas(T, perna, grupos["quente"]))
```

## Resultados obtidos

Banco cedido pela Fiocruz Rondônia (ensaio de fotobiomodulação no CEMETRON): 355 arquivos, dos quais
183 (51,5%) são radiométricos, de 27 pacientes, em 0, 24 e 48 h. O lote completo é processado em cerca
de 10 s. A validação usou 20 imagens (uma por paciente) contornadas manualmente no LabelMe.

| Segmentação | Dice mediano (mín.-máx.) | IoU | Hausdorff 95% (px) |
|---|---|---|---|
| **Otsu + limpeza** | **0,82** (0,72-0,92) | 0,70 | 16,5 |
| Chan-Vese | 0,80 (0,72-0,91) | 0,67 | 16,3 |
| GrabCut | 0,72 (0,26-0,92) | 0,56 | 23,4 |
| Remarcação da mesma anotadora (5 imagens) | 0,98 (0,98-0,99) | - | 1 |

- O p95 da temperatura da perna quase não depende da máscara (viés -0,01 °C; ICC 1,00); a média
  erra cerca de 0,3 °C (ICC 0,97); o desvio-padrão e a área quente dependem muito dela (ICC 0,37 e 0,28).
- No FCM_S, α e semente quase não mudam a região quente; o número de grupos *c* muda muito
  (área quente de 28% com *c* = 4 para 12% com *c* = 8).

![Exemplo](docs/figuras/fig_exemplo.png)
![Influência dos parâmetros](docs/figuras/fig_parametros.png)
![Validação](docs/figuras/fig_validacao.png)

## Dados

**As imagens dos pacientes não estão neste repositório.** São dados de saúde de um ensaio clínico,
protegidos pela LGPD (Lei nº 13.709/2018), e o acesso depende da Fiocruz Rondônia. A pasta `dados/`
está no `.gitignore`. Para testar, use qualquer imagem radiométrica de câmera FLIR (C2, C3, C5, E-series,
ONE com modo radiométrico).

## Estrutura

```
termoseg/
├── app.py                    interface Streamlit
├── termoseg/
│   ├── flir.py               leitura radiométrica e alinhamento da foto
│   ├── segmentacao.py        Otsu + limpeza, Chan-Vese, GrabCut
│   ├── agrupamento.py        K-means, Otsu multinível, FCM, FCM_S, FLICM
│   ├── metricas.py           medidas térmicas, Dice, IoU, Hausdorff, ICC, Bland-Altman
│   └── labelme.py            marcações do LabelMe para máscaras na grade térmica
├── scripts/
│   ├── processar_pasta.py    processamento em lote
│   └── validar_labelme.py    validação contra marcações manuais
├── docs/figuras/             figuras e telas usadas no artigo
└── requirements.txt
```

## Referências principais

- Krinidis e Chatzis (2010) - FLICM. DOI 10.1109/TIP.2010.2040763
- Ahmed et al. (2002) - FCM com restrição espacial. DOI 10.1109/42.996338
- Chen e Zhang (2004) - FCM_S1 (média local pré-calculada). DOI 10.1109/TSMCB.2004.831165
- Bezdek, Ehrlich e Full (1984) - FCM. DOI 10.1016/0098-3004(84)90020-7
- Otsu (1979) - limiar por histograma. DOI 10.1109/TSMC.1979.4310076
- Chan e Vese (2001) - contornos ativos sem bordas. DOI 10.1109/83.902291
- Márquez-Neila, Baumela e Álvarez (2014) - Chan-Vese morfológico. DOI 10.1109/TPAMI.2013.106
- Rother, Kolmogorov e Blake (2004) - GrabCut. DOI 10.1145/1015706.1015720
