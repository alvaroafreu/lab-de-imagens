"""
BACK-END do Lab de Imagens.

O front-end (app.py) só conhece UMA função: `processar`. Ela recebe o id do processo, a
imagem (Pillow) e os parâmetros escolhidos na tela, e devolve a imagem de saída e as
imagens acessórias. Todo o cálculo mora nos módulos abaixo, um por categoria:

    canais.py       decomposição RGB, decomposição HSV
    intensidade.py  limiarização, logarítmica, potência (gama), equalização, fatiamento
    suavizacao.py   média gaussiana, mediana, mínimo, máximo, mediana adaptativa
    realce.py       máscara de aguçamento, Laplaciano, Sobel
    frequencia.py   gaussiano e Butterworth (passa-baixa e passa-alta)
    ruido.py        gaussiano, sal, pimenta, sal e pimenta
    utilitarios.py  ferramentas compartilhadas (arredondar, filtrar, etc.)
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from . import canais, frequencia, intensidade, realce, ruido, suavizacao
from .utilitarios import Resultado

# Cada entrada liga o id usado no front-end à função do back-end, traduzindo os nomes dos
# parâmetros da tela (p) para os argumentos da função. Um processo por linha, na mesma
# ordem do menu lateral.
REGISTRO = {
    # Canais de cor
    "rgb":           lambda a, p: canais.decompor_rgb(a),
    "hsv":           lambda a, p: canais.decompor_hsv(a),
    # Brilho e contraste
    "limiar":        lambda a, p: intensidade.limiarizacao(a, p["k"]),
    "log":           lambda a, p: intensidade.transformacao_logaritmica(a, p["c"]),
    "potencia":      lambda a, p: intensidade.transformacao_potencia(a, p["c"], p["gama"]),
    "equaliza":      lambda a, p: intensidade.equalizacao_histograma(a),
    "fatia":         lambda a, p: intensidade.fatiamento_intensidade(
                         a, p["faixa"]["min"], p["faixa"]["max"], p["preservar"]),
    # Suavização e limpeza
    "gauss":         lambda a, p: suavizacao.filtro_media_gaussiana(a, p["sigma"], p["janela"]),
    "mediana":       lambda a, p: suavizacao.filtro_mediana(a, p["janela"]),
    "minimo":        lambda a, p: suavizacao.filtro_minimo(a, p["janela"]),
    "maximo":        lambda a, p: suavizacao.filtro_maximo(a, p["janela"]),
    "mediana_adapt": lambda a, p: suavizacao.filtro_mediana_adaptativa(a, p["smax"]),
    # Realce e bordas
    "agucamento":    lambda a, p: realce.mascara_agucamento(a, p["k"], p["janela"]),
    "laplaciano":    lambda a, p: realce.realce_laplaciano(a, p["janela"]),
    "sobel":         lambda a, p: realce.gradiente_sobel(a, p["janela"]),
    # Filtros de frequência
    "gauss_freq":    lambda a, p: frequencia.filtro_gaussiano_frequencia(
                         a, p["tipo"] == "Passa-alta", p["corte"]),
    "butterworth":   lambda a, p: frequencia.filtro_butterworth_frequencia(
                         a, p["tipo"] == "Passa-alta", p["corte"], p["ordem"]),
    # Ruído
    "ruido_gauss":   lambda a, p: ruido.ruido_gaussiano(a, p["sigma"], p["media"]),
    "sal":           lambda a, p: ruido.ruido_sal(a, p["ps"]),
    "pimenta":       lambda a, p: ruido.ruido_pimenta(a, p["pp"]),
    "sal_pimenta":   lambda a, p: ruido.ruido_sal_e_pimenta(a, p["ps"], p["pp"]),
}


def _para_pillow(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.ascontiguousarray(a, dtype=np.uint8))  # 2D -> 'L', 3D -> 'RGB'


def processar(proc_id: str, img: Image.Image, params: dict) -> dict:
    """Aplica o processo `proc_id` à imagem e devolve:
        {"saida": imagem Pillow, "extras": [(título, imagem Pillow), ...]}

    Levanta ValueError (com uma mensagem em português) se o processo não serve para o tipo
    da imagem, por exemplo equalização em imagem colorida.
    """
    if proc_id not in REGISTRO:
        raise ValueError(f"Processo desconhecido: {proc_id}")
    if img.mode not in ("L", "RGB"):
        raise ValueError("A imagem precisa ser cinza de 8 bits ou RGB de 24 bits.")
    resultado: Resultado = REGISTRO[proc_id](np.asarray(img), params)
    return {
        "saida": _para_pillow(resultado.saida),
        "extras": [(titulo, _para_pillow(im)) for titulo, im in resultado.extras],
    }
