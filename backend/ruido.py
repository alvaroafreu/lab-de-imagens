"""
RUÍDO: estraga a imagem de propósito para testar os filtros de limpeza.

Todos sorteiam números aleatórios independentes para cada pixel (e para cada canal, em
imagens RGB). O gerador pode receber uma `semente` para o resultado ser repetível, útil
em testes; sem semente, cada clique em "Aplicar" produz um ruído diferente.
"""
from __future__ import annotations

import numpy as np

from .utilitarios import NIVEL_MAXIMO, Resultado, limitar_uint8


def _gerador(semente):
    return np.random.default_rng(semente)


# ============================================================================
# RUÍDO ADITIVO GAUSSIANO
# ============================================================================


def ruido_gaussiano(a: np.ndarray, sigma: float, media: float, semente=None) -> Resultado:
    """g = f + n, com n sorteado de uma normal de média `media` e desvio `sigma`.

    A maior parte das perturbações é pequena e poucas são grandes (curva em sino).
    sigma é a intensidade do ruído; a média desloca o brilho geral (positiva clareia,
    negativa escurece). O padrão do front-end (sigma = 20, ~8% de 255) é visível sem
    destruir a imagem. O resultado é saturado em [0, 255].
    """
    n = _gerador(semente).normal(loc=media, scale=sigma, size=a.shape)
    return Resultado(saida=limitar_uint8(a.astype(np.float64) + n))


# ============================================================================
# RUÍDO SAL
# ============================================================================


def ruido_sal(a: np.ndarray, probabilidade_pct: float, semente=None) -> Resultado:
    """Cada pixel vira branco (255) com probabilidade Ps; senão fica como está.

    O front-end informa a probabilidade em porcentagem (0 a 50), por isso dividimos por 100.
    """
    ps = probabilidade_pct / 100.0
    saida = a.copy()
    saida[_gerador(semente).random(a.shape) < ps] = NIVEL_MAXIMO
    return Resultado(saida=saida)


# ============================================================================
# RUÍDO PIMENTA
# ============================================================================


def ruido_pimenta(a: np.ndarray, probabilidade_pct: float, semente=None) -> Resultado:
    """Cada pixel vira preto (0) com probabilidade Pp; senão fica como está."""
    pp = probabilidade_pct / 100.0
    saida = a.copy()
    saida[_gerador(semente).random(a.shape) < pp] = 0
    return Resultado(saida=saida)


# ============================================================================
# RUÍDO SAL E PIMENTA
# ============================================================================


def ruido_sal_e_pimenta(a: np.ndarray, sal_pct: float, pimenta_pct: float, semente=None) -> Resultado:
    """Cada pixel vira branco com prob. Ps, preto com prob. Pp, ou fica como está (1 - Ps - Pp).

    Sorteamos UM número u entre 0 e 1 por pixel e dividimos o intervalo em faixas que não se
    sobrepõem: [0, Ps) -> sal; [Ps, Ps + Pp) -> pimenta; o resto -> intacto. Assim as
    probabilidades saem exatas. Ps e Pp diferentes dão um ruído assimétrico.
    """
    ps, pp = sal_pct / 100.0, pimenta_pct / 100.0
    u = _gerador(semente).random(a.shape)
    saida = a.copy()
    saida[u < ps] = NIVEL_MAXIMO
    saida[(u >= ps) & (u < ps + pp)] = 0
    return Resultado(saida=saida)
