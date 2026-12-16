import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes
from skimage.filters import threshold_otsu
from skimage.morphology import disk, opening, remove_small_objects
from skimage.segmentation import morphological_chan_vese


def limiar_otsu(temperatura: np.ndarray) -> tuple[np.ndarray, float]:
    t = threshold_otsu(temperatura)
    return temperatura > t, float(t)


def limpar_mascara(mascara: np.ndarray, raio: int = 2, area_minima: int = 500) -> np.ndarray:
    m = opening(mascara, disk(raio)) if raio > 0 else mascara.copy()
    m = binary_fill_holes(m)
    if area_minima <= 1:
        return m
    try:
        return remove_small_objects(m, max_size=area_minima - 1)
    except TypeError:
        return remove_small_objects(m, min_size=area_minima)


def otsu_limpeza(temperatura, raio=2, area_minima=500) -> np.ndarray:
    m, _ = limiar_otsu(temperatura)
    return limpar_mascara(m, raio, area_minima)


def chan_vese(temperatura, num_iter=35, suavizacao=1) -> np.ndarray:
    m = morphological_chan_vese(
        temperatura,
        num_iter=num_iter,
        init_level_set="checkerboard",
        smoothing=suavizacao,
    ).astype(bool)
    if temperatura[m].mean() < temperatura[~m].mean():
        m = ~m
    return m


def grabcut(temperatura, margem=4, num_iter=5, rect=None) -> np.ndarray:
    norm = cv2.normalize(temperatura, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    img = cv2.applyColorMap(norm, cv2.COLORMAP_INFERNO)
    h, w = temperatura.shape
    if rect is None:
        rect = (margem, margem, w - 2 * margem, h - 2 * margem)
    mk = np.zeros((h, w), np.uint8)
    cv2.grabCut(img, mk, rect, np.zeros((1, 65)), np.zeros((1, 65)), num_iter, cv2.GC_INIT_WITH_RECT)
    return (mk == cv2.GC_FGD) | (mk == cv2.GC_PR_FGD)


METODOS = {
    "Otsu + limpeza": otsu_limpeza,
    "Chan-Vese": chan_vese,
    "GrabCut": grabcut,
}


def segmentar(temperatura, metodo="Otsu + limpeza", **params) -> np.ndarray:
    return METODOS[metodo](temperatura, **params).astype(bool)
