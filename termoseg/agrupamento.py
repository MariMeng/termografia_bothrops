import numpy as np
from scipy.ndimage import convolve
from skimage.filters import threshold_multiotsu
from sklearn.cluster import KMeans


def _montar(temperatura, mascara, rotulos, centroides, c):
    mapa = np.zeros(temperatura.shape, dtype=int)
    mapa[mascara] = rotulos
    return dict(centroides=np.asarray(centroides), mapa=mapa, quente=mapa == c)


def _ordenar(v, u):
    ordem = np.argsort(v)
    return v[ordem], u[ordem, :]


def kmeans(temperatura, mascara, c=6, semente=42):
    x = temperatura[mascara].reshape(-1, 1)
    km = KMeans(n_clusters=c, random_state=semente, n_init=10).fit(x)
    ordem = np.argsort(km.cluster_centers_.ravel())
    novo = np.empty(c, int)
    novo[ordem] = np.arange(1, c + 1)
    return _montar(temperatura, mascara, novo[km.labels_], km.cluster_centers_.ravel()[ordem], c)


def multiotsu(temperatura, mascara, c=4):
    x = temperatura[mascara]
    limiares = threshold_multiotsu(x, classes=c)
    rot = np.digitize(x, bins=limiares) + 1
    centros = [x[rot == k].mean() for k in range(1, c + 1)]
    return _montar(temperatura, mascara, rot, centros, c)


def _fcm_iter(x, c, m, max_iter, tol, semente, dist_fn, centro_fn):
    rng = np.random.default_rng(semente)
    u = rng.random((c, x.size))
    u /= u.sum(axis=0, keepdims=True)
    eps = 1e-10
    exp = 1.0 / (m - 1.0)
    for it in range(max_iter):
        u_ant = u
        v = centro_fn(u ** m)
        D = dist_fn(u, v) + eps
        inv = D ** (-exp)
        u = inv / inv.sum(axis=0, keepdims=True)
        if np.max(np.abs(u - u_ant)) < tol:
            break
    return v, u, it + 1


def fcm(temperatura, mascara, c=6, m=2.0, max_iter=150, tol=1e-4, semente=42):
    x = temperatura[mascara].astype(float)
    v, u, it = _fcm_iter(
        x, c, m, max_iter, tol, semente,
        dist_fn=lambda u, v: (x[None] - v[:, None]) ** 2,
        centro_fn=lambda um: (um @ x) / um.sum(axis=1),
    )
    v, u = _ordenar(v, u)
    r = _montar(temperatura, mascara, np.argmax(u, 0) + 1, v, c)
    r.update(pertinencia=u, iteracoes=it)
    return r


def _media_local(temperatura, mascara):
    k = np.ones((3, 3))
    soma = convolve(np.where(mascara, temperatura, 0.0), k, mode="constant")
    qtd = convolve(mascara.astype(float), k, mode="constant")
    return np.divide(soma, qtd, out=np.zeros_like(temperatura, dtype=float), where=qtd > 0)


def fcm_s(temperatura, mascara, c=6, m=2.0, alpha=0.5, max_iter=150, tol=1e-4, semente=42):
    x = temperatura[mascara].astype(float)
    xb = _media_local(temperatura, mascara)[mascara]
    v, u, it = _fcm_iter(
        x, c, m, max_iter, tol, semente,
        dist_fn=lambda u, v: (x[None] - v[:, None]) ** 2 + alpha * (xb[None] - v[:, None]) ** 2,
        centro_fn=lambda um: (um @ (x + alpha * xb)) / ((1 + alpha) * um.sum(axis=1)),
    )
    v, u = _ordenar(v, u)
    r = _montar(temperatura, mascara, np.argmax(u, 0) + 1, v, c)
    r.update(pertinencia=u, iteracoes=it)
    return r


def flicm(temperatura, mascara, c=6, m=2.0, max_iter=150, tol=1e-4, semente=42):
    x = temperatura[mascara].astype(float)
    wo = 0.5
    wd = 1.0 / (np.sqrt(2.0) + 1.0)
    ker = np.array([[wd, wo, wd], [wo, 0.0, wo], [wd, wo, wd]])

    def dist(u, v):
        d2 = (x[None] - v[:, None]) ** 2
        termo = ((1.0 - u) ** m) * d2
        G = np.empty_like(d2)
        for k in range(c):
            mk = np.zeros(temperatura.shape)
            mk[mascara] = termo[k]
            G[k] = convolve(mk, ker, mode="constant")[mascara]
        return d2 + G

    v, u, it = _fcm_iter(
        x, c, m, max_iter, tol, semente,
        dist_fn=dist,
        centro_fn=lambda um: (um @ x) / um.sum(axis=1),
    )
    v, u = _ordenar(v, u)
    r = _montar(temperatura, mascara, np.argmax(u, 0) + 1, v, c)
    r.update(pertinencia=u, iteracoes=it)
    return r


METODOS = {
    "K-means": kmeans,
    "Otsu multinível": multiotsu,
    "FCM": fcm,
    "FCM_S": fcm_s,
    "FLICM": flicm,
}


def agrupar(temperatura, mascara, metodo="FCM_S", **params) -> dict:
    return METODOS[metodo](temperatura, mascara, **params)
