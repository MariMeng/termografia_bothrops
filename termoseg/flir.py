import io
import struct

import numpy as np
from PIL import Image


def _payload_flir(raw: bytes) -> bytes:
    i, partes = 2, {}
    while i < len(raw) - 4:
        if raw[i] != 0xFF:
            break
        marcador = raw[i + 1]
        if marcador == 0xDA:
            break
        tamanho = struct.unpack(">H", raw[i + 2:i + 4])[0]
        seg = raw[i + 4:i + 2 + tamanho]
        if marcador == 0xE1 and seg[:5] == b"FLIR\x00":
            partes[seg[6]] = seg[8:]
        i += 2 + tamanho
    return b"".join(partes[k] for k in sorted(partes))


def _registros_fff(fff: bytes) -> dict:
    if fff[:4] != b"FFF\x00":
        raise ValueError("A imagem não contém dados radiométricos FLIR (FFF).")
    dir_off, n_reg = struct.unpack(">II", fff[24:32])
    regs = {}
    for k in range(n_reg):
        e = fff[dir_off + 32 * k: dir_off + 32 * k + 32]
        tipo, _, _, _, off, tam = struct.unpack(">HHIIII", e[:20])
        if tipo:
            regs.setdefault(tipo, fff[off:off + tam])
    return regs


def eh_radiometrica(caminho_ou_bytes) -> bool:
    raw = _ler_bytes(caminho_ou_bytes)
    try:
        return 1 in _registros_fff(_payload_flir(raw))
    except (ValueError, struct.error):
        return False


def _ler_bytes(caminho_ou_bytes) -> bytes:
    if isinstance(caminho_ou_bytes, (bytes, bytearray)):
        return bytes(caminho_ou_bytes)
    with open(caminho_ou_bytes, "rb") as f:
        return f.read()


def parametros_camera(regs: dict) -> dict:
    ci = regs[32]
    f = lambda o: struct.unpack("<f", ci[o:o + 4])[0]
    return dict(
        emissividade=f(0x20),
        distancia_m=f(0x24),
        T_refletida_K=f(0x28),
        T_atm_K=f(0x2C),
        umidade=f(0x3C),
        R1=f(0x58),
        B=f(0x5C),
        F=f(0x60),
        alpha1=f(0x70),
        alpha2=f(0x74),
        beta1=f(0x78),
        beta2=f(0x7C),
        X=f(0x80),
        O=struct.unpack("<i", ci[0x308:0x30C])[0],
        R2=f(0x30C),
    )


def temperatura_celsius(regs: dict) -> np.ndarray:
    rd = regs[1]
    a = np.array(Image.open(io.BytesIO(rd[32:]))).astype(np.uint16)
    a = ((a >> 8) | ((a & 0xFF) << 8)).astype(np.float64)
    p = parametros_camera(regs)
    t_atm_c = p["T_atm_K"] - 273.15
    h2o = p["umidade"] * np.exp(
        1.5587
        + 0.06939 * t_atm_c
        - 0.00027816 * t_atm_c ** 2
        + 0.00000068455 * t_atm_c ** 3
    )
    d = np.sqrt(p["distancia_m"])
    tau = (
        p["X"] * np.exp(-d * (p["alpha1"] + p["beta1"] * np.sqrt(h2o)))
        + (1 - p["X"]) * np.exp(-d * (p["alpha2"] + p["beta2"] * np.sqrt(h2o)))
    )
    bruto = lambda T: p["R1"] / (p["R2"] * (np.exp(p["B"] / T) - p["F"])) - p["O"]
    e = p["emissividade"]
    objeto = (
        a - (1 - e) * tau * bruto(p["T_refletida_K"]) - (1 - tau) * bruto(p["T_atm_K"])
    ) / (e * tau)
    return p["B"] / np.log(p["R1"] / (p["R2"] * (objeto + p["O"])) + p["F"]) - 273.15


def foto_alinhada(regs: dict, tamanho=(640, 480)) -> np.ndarray:
    e = regs[14]
    vis = np.array(Image.open(io.BytesIO(e[e.find(b"\xff\xd8"):])).convert("RGB"))
    pip = regs[42]
    escala = struct.unpack("<f", pip[0:4])[0]
    ox, oy = struct.unpack("<hh", pip[4:8])
    H, W = vis.shape[:2]
    cw, ch = W / escala, H / escala
    cx, cy = W / 2 + ox, H / 2 + oy
    x0, y0 = int(round(cx - cw / 2)), int(round(cy - ch / 2))
    recorte = vis[max(y0, 0):int(y0 + ch), max(x0, 0):int(x0 + cw)]
    return np.array(Image.fromarray(recorte).resize(tamanho))


def ler_flir(caminho_ou_bytes) -> dict:
    regs = _registros_fff(_payload_flir(_ler_bytes(caminho_ou_bytes)))
    saida = dict(temperatura=temperatura_celsius(regs), parametros=parametros_camera(regs))
    saida["foto"] = foto_alinhada(regs) if 14 in regs and 42 in regs else None
    return saida
