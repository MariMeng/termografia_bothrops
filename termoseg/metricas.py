import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt


def medidas_termicas(temperatura, mascara, quente=None) -> dict:
    v = temperatura[mascara]
    fundo = float(np.median(temperatura[~mascara])) if (~mascara).any() else np.nan
    out = dict(
        T_media=float(v.mean()),
        T_max=float(v.max()),
        p95=float(np.percentile(v, 95)),
        desvio=float(v.std()),
        T_fundo=fundo,
        T_media_menos_fundo=float(v.mean() - fundo),
        p95_menos_fundo=float(np.percentile(v, 95) - fundo),
        area_perna_px=int(mascara.sum()),
    )
    if quente is not None:
        out["area_quente_pct"] = float(100 * quente.sum() / mascara.sum())
    return out


def assimetria(temperatura, perna_a, perna_b) -> dict:
    return dict(
        dT_media=float(temperatura[perna_a].mean() - temperatura[perna_b].mean()),
        dT_p95=float(np.percentile(temperatura[perna_a], 95) - np.percentile(temperatura[perna_b], 95)),
    )


def dice(a, b) -> float:
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else np.nan


def iou(a, b) -> float:
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else np.nan


def hausdorff95(a, b) -> float:
    if a.sum() == 0 or b.sum() == 0:
        return np.nan
    ba = a & ~binary_erosion(a)
    bb = b & ~binary_erosion(b)
    d = np.concatenate([distance_transform_edt(~bb)[ba], distance_transform_edt(~ba)[bb]])
    return float(np.percentile(d, 95))


def comparar_mascaras(auto, ref) -> dict:
    return dict(
        dice=dice(auto, ref),
        iou=iou(auto, ref),
        hd95=hausdorff95(auto, ref),
        precisao=float((auto & ref).sum() / max(auto.sum(), 1)),
        sensibilidade=float((auto & ref).sum() / max(ref.sum(), 1)),
    )


def icc_2_1(x, y) -> float:
    X = np.column_stack([x, y])
    n, k = X.shape
    gm = X.mean()
    rm = X.mean(1)
    cm = X.mean(0)
    msr = k * ((rm - gm) ** 2).sum() / (n - 1)
    msc = n * ((cm - gm) ** 2).sum() / (k - 1)
    mse = ((X - rm[:, None] - cm[None, :] + gm) ** 2).sum() / ((n - 1) * (k - 1))
    return float((msr - mse) / (msr + (k - 1) * mse + k * (msc - mse) / n))


def bland_altman(x, y) -> dict:
    d = np.asarray(x) - np.asarray(y)
    s = d.std(ddof=1)
    return dict(
        vies=float(d.mean()),
        lim_inf=float(d.mean() - 1.96 * s),
        lim_sup=float(d.mean() + 1.96 * s),
    )
