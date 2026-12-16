import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from termoseg import agrupar, eh_radiometrica, ler_flir, medidas_termicas, segmentar


def main():
    ap = argparse.ArgumentParser(
        description="Processa todas as imagens FLIR de uma pasta e grava as medidas térmicas em CSV."
    )
    ap.add_argument("pasta")
    ap.add_argument("saida")
    ap.add_argument("--segmentacao", default="Otsu + limpeza")
    ap.add_argument("--agrupamento", default="FCM_S")
    ap.add_argument("--c", type=int, default=6)
    ap.add_argument("--alpha", type=float, default=0.5)
    a = ap.parse_args()

    linhas = []
    ignoradas = []
    for img in sorted(Path(a.pasta).rglob("*.jp*g")):
        if not eh_radiometrica(img):
            ignoradas.append(img.name)
            continue
        T = ler_flir(img)["temperatura"]
        m = segmentar(T, a.segmentacao)
        params = {"c": a.c} | ({"alpha": a.alpha} if a.agrupamento == "FCM_S" else {})
        q = agrupar(T, m, a.agrupamento, **params)["quente"]
        linhas.append(dict(arquivo=str(img.relative_to(a.pasta)), **medidas_termicas(T, m, q)))

    pd.DataFrame(linhas).to_csv(a.saida, index=False)
    print(f"{len(linhas)} imagens radiométricas processadas; {len(ignoradas)} sem dados térmicos ignoradas.")


if __name__ == "__main__":
    main()
