import os
import tempfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from skimage.measure import find_contours

from termoseg import (
    METODOS_AGRUPAMENTO,
    METODOS_SEGMENTACAO,
    agrupar,
    comparar_mascaras,
    ler_flir,
    medidas_termicas,
    segmentar,
)
from termoseg.labelme import mascaras_labelme

st.set_page_config(page_title="TermoSeg", layout="wide")


@st.cache_data(show_spinner=False)
def carregar(conteudo: bytes):
    return ler_flir(conteudo)


@st.cache_data(show_spinner=False)
def rodar_segmentacao(T, metodo, params):
    return segmentar(T, metodo, **dict(params))


@st.cache_data(show_spinner=False)
def rodar_agrupamento(T, mascara, metodo, params):
    r = agrupar(T, mascara, metodo, **dict(params))
    return r["centroides"], r["mapa"], r["quente"]


def contornos(ax, mascara, cor, estilo="-", lw=1.4):
    for c in find_contours(mascara.astype(float), 0.5):
        ax.plot(c[:, 1], c[:, 0], color=cor, ls=estilo, lw=lw)


def figura(w=4.2, h=3.2):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xticks([])
    ax.set_yticks([])
    return fig, ax


st.sidebar.title("TermoSeg")
st.sidebar.caption("Segmentação e agrupamento de termogramas radiométricos FLIR")
arq = st.sidebar.file_uploader("Imagem FLIR radiométrica (.jpg)", type=["jpg", "jpeg"])
arq_json = st.sidebar.file_uploader("Marcação de referência do LabelMe (.json, opcional)", type=["json"])

st.sidebar.header("1. Segmentação da perna")
met_seg = st.sidebar.selectbox("Método", list(METODOS_SEGMENTACAO))
if met_seg == "Otsu + limpeza":
    p_seg = dict(
        raio=st.sidebar.slider("Raio da abertura (px)", 0, 5, 2),
        area_minima=st.sidebar.slider("Área mínima de objeto (px)", 1, 2000, 500, step=50),
    )
elif met_seg == "Chan-Vese":
    p_seg = dict(
        num_iter=st.sidebar.slider("Iterações", 5, 150, 35, step=5),
        suavizacao=st.sidebar.slider("Suavização", 0, 4, 1),
    )
else:
    p_seg = dict(
        margem=st.sidebar.slider("Margem do retângulo (px)", 1, 40, 4),
        num_iter=st.sidebar.slider("Iterações", 1, 15, 5),
    )

st.sidebar.header("2. Agrupamento das temperaturas")
met_ag = st.sidebar.selectbox("Método ", list(METODOS_AGRUPAMENTO), index=3)
c = st.sidebar.slider("Número de grupos (c)", 2, 10, 4 if met_ag == "Otsu multinível" else 6)
p_ag = dict(c=c)
if met_ag in ("FCM", "FCM_S", "FLICM"):
    p_ag["m"] = st.sidebar.slider("Fuzzificador (m)", 1.5, 3.0, 2.0, step=0.1)
if met_ag == "FCM_S":
    p_ag["alpha"] = st.sidebar.slider("Peso da vizinhança (α)", 0.0, 3.0, 0.5, step=0.1)
if met_ag != "Otsu multinível":
    p_ag["semente"] = int(st.sidebar.number_input("Semente", 0, 10_000, 42))

if arq is None:
    st.title("TermoSeg")
    st.write(
        "Envie uma imagem radiométrica FLIR na barra lateral para começar. "
        "A ferramenta extrai a temperatura de cada pixel, segmenta a perna, "
        "agrupa as temperaturas em faixas e calcula medidas térmicas."
    )
    st.stop()

dados = carregar(arq.getvalue())
T, foto = dados["temperatura"], dados["foto"]
mascara = rodar_segmentacao(T, met_seg, tuple(p_seg.items()))
if mascara.sum() < 10:
    st.error("A segmentação não encontrou a perna com esses parâmetros.")
    st.stop()

centroides, mapa, quente = rodar_agrupamento(T, mascara, met_ag, tuple(p_ag.items()))
med = medidas_termicas(T, mascara, quente)

st.title(f"TermoSeg - {arq.name}")
k1, k2, k3, k4, k5 = st.columns(5)
k1.metric("T média da perna", f"{med['T_media']:.2f} °C")
k2.metric("p95 da perna", f"{med['p95']:.2f} °C")
k3.metric("Fundo (mediana)", f"{med['T_fundo']:.2f} °C")
k4.metric("p95 - fundo", f"{med['p95_menos_fundo']:.2f} °C")
k5.metric("Área quente", f"{med['area_quente_pct']:.1f} %")

abas = st.tabs([
    "Imagem",
    "Segmentação",
    "Agrupamento",
    "Influência dos parâmetros",
    "Comparar métodos",
    "Validação com marcação",
])

with abas[0]:
    a, b = st.columns(2)
    fig, ax = figura()
    im = ax.imshow(T, cmap="inferno")
    fig.colorbar(im, ax=ax, label="°C")
    ax.set_title("Temperatura (160 x 120)")
    a.pyplot(fig)
    plt.close(fig)

    if foto is not None:
        fig, ax = figura()
        ax.imshow(foto)
        ax.set_title("Foto visível alinhada")
        b.pyplot(fig)
        plt.close(fig)

    p = dados["parametros"]
    st.caption(
        f"Emissividade {p['emissividade']:.2f} | distância {p['distancia_m']:.2f} m | "
        f"umidade {100 * p['umidade']:.0f}% | T refletida {p['T_refletida_K'] - 273.15:.1f} °C"
    )

with abas[1]:
    a, b = st.columns(2)
    fig, ax = figura()
    ax.imshow(T, cmap="inferno")
    contornos(ax, mascara, "#7fd3ff")
    ax.set_title(f"{met_seg}: contorno da perna")
    a.pyplot(fig)
    plt.close(fig)

    fig, ax = figura()
    ax.imshow(mascara, cmap="gray")
    ax.set_title("Máscara binária")
    b.pyplot(fig)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 2.4))
    ax.hist(T[~mascara], bins=60, color="#b8c4d0", label="fundo")
    ax.hist(T[mascara], bins=60, color="#e8a07a", alpha=0.8, label="perna")
    ax.set_xlabel("Temperatura (°C)")
    ax.set_ylabel("pixels")
    ax.legend(frameon=False)
    st.pyplot(fig)
    plt.close(fig)

with abas[2]:
    a, b = st.columns(2)
    fig, ax = figura()
    im = ax.imshow(np.ma.masked_equal(mapa, 0), cmap="inferno")
    fig.colorbar(im, ax=ax, label="grupo (1 = mais frio)")
    ax.set_title(f"{met_ag}, c = {c}")
    a.pyplot(fig)
    plt.close(fig)

    fig, ax = figura()
    ax.imshow(T, cmap="gray")
    ax.imshow(np.ma.masked_where(~quente, quente), cmap="autumn", alpha=0.8)
    ax.set_title("Região do grupo mais quente")
    b.pyplot(fig)
    plt.close(fig)

    st.dataframe(
        pd.DataFrame({
            "grupo": range(1, len(centroides) + 1),
            "centro (°C)": np.round(centroides, 2),
            "pixels": [int((mapa == k).sum()) for k in range(1, len(centroides) + 1)],
        }),
        hide_index=True,
    )
    linha = dict(imagem=arq.name, segmentacao=met_seg, agrupamento=met_ag, **p_ag, **med)
    st.download_button(
        "Baixar medidas (CSV)",
        pd.DataFrame([linha]).to_csv(index=False).encode(),
        file_name="medidas.csv",
    )

with abas[3]:
    st.write(
        "Varia um parâmetro de cada vez e mede quanto a região quente muda em relação "
        "à configuração atual (Dice = 1 significa região idêntica)."
    )
    param = st.radio("Parâmetro", ["Número de grupos (c)", "α do FCM_S", "Semente"], horizontal=True)
    if param == "Número de grupos (c)":
        valores = list(range(2, 7)) if met_ag == "Otsu multinível" else list(range(3, 10))
        base = dict(p_ag)
        variar = lambda v: {**base, "c": v}
    elif param == "α do FCM_S":
        valores = [0.0, 0.2, 0.5, 1.0, 2.0, 3.0]
        base = {**p_ag}
        base.pop("alpha", None)
        variar = lambda v: {**base, "alpha": v}
    else:
        valores = [1, 7, 42, 123, 2024]
        base = dict(p_ag)
        variar = lambda v: {**base, "semente": v}

    met_var = "FCM_S" if param == "α do FCM_S" else met_ag
    if met_var == "Otsu multinível" and param == "Semente":
        st.info("O Otsu multinível é determinístico: não usa semente.")
    else:
        params_ref = tuple(p_ag.items()) if met_var == met_ag else tuple({"c": c, "alpha": 0.5}.items())
        ref = rodar_agrupamento(T, mascara, met_var, params_ref)[2]
        linhas = []
        for v in valores:
            pv = {
                k: val
                for k, val in variar(v).items()
                if not (met_var == "Otsu multinível" and k in ("m", "semente"))
            }
            h = rodar_agrupamento(T, mascara, met_var, tuple(pv.items()))[2]
            linhas.append({
                "valor": v,
                "área quente (%)": 100 * h.sum() / mascara.sum(),
                "Dice com a configuração atual": comparar_mascaras(h, ref)["dice"],
            })
        df = pd.DataFrame(linhas)
        g, t = st.columns([3, 2])
        fig, ax = plt.subplots(figsize=(5, 2.6))
        ax.plot(df["valor"], df["área quente (%)"], "o-", color="#c9784f")
        ax.set_xlabel(param)
        ax.set_ylabel("área quente (%)")
        g.pyplot(fig)
        plt.close(fig)
        t.dataframe(df.round(3), hide_index=True)

with abas[4]:
    if st.button("Rodar as 15 combinações (3 segmentações x 5 agrupamentos)"):
        linhas = []
        mascaras = {}
        for ms in METODOS_SEGMENTACAO:
            mk = rodar_segmentacao(T, ms, ())
            mascaras[ms] = mk
            for ma in METODOS_AGRUPAMENTO:
                pa = {"c": 4} if ma == "Otsu multinível" else {"c": 6}
                h = rodar_agrupamento(T, mk, ma, tuple(pa.items()))[2]
                m_ = medidas_termicas(T, mk, h)
                linhas.append(
                    dict(
                        segmentacao=ms,
                        agrupamento=ma,
                        area_perna_px=m_["area_perna_px"],
                        T_media=m_["T_media"],
                        p95=m_["p95"],
                        area_quente_pct=m_["area_quente_pct"],
                    )
                )
        st.dataframe(pd.DataFrame(linhas).round(2), hide_index=True)
        ref = mascaras["Otsu + limpeza"]
        resumo = ", ".join(
            f"{k}: {comparar_mascaras(v, ref)['dice']:.3f}"
            for k, v in mascaras.items()
            if k != "Otsu + limpeza"
        )
        st.caption(f"Concordância entre as segmentações (Dice com Otsu + limpeza): {resumo}")

with abas[5]:
    if arq_json is None:
        st.info("Envie o .json do LabelMe desta imagem para comparar a segmentação com a marcação manual.")
    else:
        with tempfile.NamedTemporaryFile("wb", suffix=".json", delete=False) as f:
            f.write(arq_json.getvalue())
            caminho = f.name
        refs = mascaras_labelme(caminho)
        os.unlink(caminho)

        gt = np.logical_or.reduce(list(refs.values()))
        comp = comparar_mascaras(mascara, gt)
        a, b = st.columns([1, 1])

        fig, ax = figura()
        ax.imshow(T, cmap="inferno")
        contornos(ax, gt, "white")
        contornos(ax, mascara, "#7fd3ff", "--")
        ax.set_title("branco: manual | azul: automática")
        a.pyplot(fig)
        plt.close(fig)

        med_gt = medidas_termicas(T, gt)
        b.dataframe(
            pd.DataFrame({
                "métrica": [
                    "Dice",
                    "IoU",
                    "Hausdorff 95% (px)",
                    "Precisão",
                    "Sensibilidade",
                    "Erro na T média (°C)",
                    "Erro no p95 (°C)",
                ],
                "valor": [
                    comp["dice"],
                    comp["iou"],
                    comp["hd95"],
                    comp["precisao"],
                    comp["sensibilidade"],
                    med["T_media"] - med_gt["T_media"],
                    med["p95"] - med_gt["p95"],
                ],
            }).round(3),
            hide_index=True,
        )
