import json

import numpy as np
from skimage.draw import polygon as preencher_poligono


def mascaras_labelme(caminho_json, grade=(120, 160), tipos=("polygon", "linestrip")) -> dict:
    with open(caminho_json, encoding="utf-8") as f:
        js = json.load(f)
    H, W = js["imageHeight"], js["imageWidth"]
    masks = {}
    for s in js["shapes"]:
        if s.get("shape_type", "polygon") not in tipos or len(s["points"]) < 3:
            continue
        p = np.asarray(s["points"])
        m = np.zeros((H, W), bool)
        rr, cc = preencher_poligono(p[:, 1], p[:, 0], (H, W))
        m[rr, cc] = True
        masks[s["label"]] = masks.get(s["label"], np.zeros((H, W), bool)) | m
    fy, fx = H // grade[0], W // grade[1]
    return {k: v.reshape(grade[0], fy, grade[1], fx).mean(axis=(1, 3)) >= 0.5 for k, v in masks.items()}


def mascara_pernas(caminho_json, **kw) -> np.ndarray:
    ms = mascaras_labelme(caminho_json, **kw)
    if not ms:
        raise ValueError(f"Nenhum polígono em {caminho_json}")
    return np.logical_or.reduce(list(ms.values()))
