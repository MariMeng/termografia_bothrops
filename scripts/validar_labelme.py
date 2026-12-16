import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from termoseg import (
    METODOS_SEGMENTACAO,
    agrupar,
    bland_altman,
    comparar_mascaras,
    icc_2_1,
    mascara_pernas,
    medidas_termicas,
    segmentar,
)


def main():
    ap = argparse.ArgumentParser(
        description="Compara as segmentações automáticas com marcações manuais do LabelMe."
    )
    ap.add_argument("pasta")
    ap.add_argument("saida")
    a = ap.parse_args()

    saida = Path(a.saida)
    saida.mkdir(parents=True, exist_ok=True)

    seg = []
    med = []
    for js in sorted(Path(a.pasta).glob("*_foto.json")):
        nome = js.name.replace("_foto.json", "")
        T = np.loadtxt(js.with_name(f"{nome}_temperatura_160x120.csv"), delimiter=";")
        gt = mascara_pernas(js)
        mascaras = {"Manual": gt} | {k: segmentar(T, k) for k in METODOS_SEGMENTACAO}
        for k, m in mascaras.items():
            if k != "Manual":
                seg.append(dict(imagem=nome, metodo=k, **comparar_mascaras(m, gt)))
            q = agrupar(T, m, "FCM_S", c=6, alpha=0.5)["quente"]
            med.append(dict(imagem=nome, mascara=k, **medidas_termicas(T, m, q)))

    seg = pd.DataFrame(seg)
    med = pd.DataFrame(med)
    seg.to_csv(saida / "validacao_segmentacao.csv", index=False)

    man = med[med.mascara == "Manual"].set_index("imagem")
    conc = []
    for k in METODOS_SEGMENTACAO:
        au = med[med.mascara == k].set_index("imagem").loc[man.index]
        for col in ["T_media", "p95", "desvio", "T_media_menos_fundo", "area_quente_pct"]:
            conc.append(
                dict(
                    mascara=k,
                    medida=col,
                    icc_2_1=icc_2_1(man[col], au[col]),
                    **bland_altman(au[col], man[col]),
                )
            )

    pd.DataFrame(conc).to_csv(saida / "concordancia_medidas.csv", index=False)
    print(seg.groupby("metodo")[["dice", "iou", "hd95"]].median().round(3))


if __name__ == "__main__":
    main()
