"""
BRILHO E CONTRASTE: transformações de intensidade (ponto a ponto).

Nestes processos cada pixel é calculado sozinho, sem olhar os vizinhos:
    s = T(r)
onde r é a intensidade original e s é a nova. Como são operações elemento a elemento,
funcionam direto em imagens cinza e coloridas (em RGB, cada canal é tratado à parte).
"""
from __future__ import annotations

import numpy as np

from .utilitarios import NIVEL_MAXIMO, Resultado, limitar_uint8


# ============================================================================
# LIMIARIZAÇÃO
# ============================================================================


def limiarizacao(a: np.ndarray, k: float) -> Resultado:
    """Binariza a imagem: g = 255 se f > k, senão g = 0.

    k é o limiar escolhido pelo usuário (0 a 255). Usamos "maior que" (>) e não
    "maior ou igual" (>=), que é a definição do livro-texto.
    """
    saida = np.where(a > k, NIVEL_MAXIMO, 0).astype(np.uint8)
    return Resultado(saida=saida)


# ============================================================================
# TRANSFORMAÇÃO DE INTENSIDADE LOGARÍTMICA
# ============================================================================


def transformacao_logaritmica(a: np.ndarray, c: float) -> Resultado:
    """s = c * log(1 + r). Clareia tons escuros e comprime os claros.

    Por que "1 + r"? O log de 0 não existe; somando 1, um pixel preto (r = 0) vira
    log(1) = 0, ou seja, continua preto.

    Valor sugerido de c = 255 / log(1 + 255) ≈ 45,99. Com ele, o branco (r = 255)
    continua em 255 e o resultado ocupa a faixa inteira; é o valor padrão do front-end.
    Com c menor a imagem fica mais escura; com c maior, os tons mais claros saturam.
    """
    r = a.astype(np.float64)
    return Resultado(saida=limitar_uint8(c * np.log1p(r)))


# ============================================================================
# TRANSFORMAÇÃO DE INTENSIDADE DE POTÊNCIA (CORREÇÃO GAMA)
# ============================================================================


def transformacao_potencia(a: np.ndarray, c: float, gama: float) -> Resultado:
    """s = c * r^gama, com r normalizado para [0, 1] e o resultado reescalado a [0, 255].

    Normalizar antes (r / 255) é essencial: assim 0 e 1 continuam sendo 0 e 1 após a
    potência, e o gama só muda os tons intermediários.
      gama < 1 -> clareia (expande os tons escuros)
      gama > 1 -> escurece (expande os tons claros)
      gama = 1 e c = 1 -> a imagem não muda
    """
    r = a.astype(np.float64) / NIVEL_MAXIMO
    return Resultado(saida=limitar_uint8(c * np.power(r, gama) * NIVEL_MAXIMO))


# ============================================================================
# EQUALIZAÇÃO DE HISTOGRAMA
# ============================================================================


def equalizacao_histograma(a: np.ndarray) -> Resultado:
    """Redistribui os tons de cinza para usar toda a faixa de 0 a 255.

    Passo a passo:
      1. Histograma: n_k = quantos pixels têm intensidade k (k = 0..255).
      2. Probabilidade: p(k) = n_k / (total de pixels).
      3. Soma acumulada (CDF): quanto da imagem tem intensidade <= k.
      4. Nova intensidade: s_k = arredonda( 255 * CDF(k) ).

    O resultado é só uma tabela de 256 posições (k -> s_k) aplicada a todos os pixels.
    Só funciona em imagem cinza: em RGB, equalizar cada canal separado distorceria as
    cores, por isso o front-end desabilita esta opção para imagens coloridas.

    Os histogramas "antes" e "depois" são desenhados pelo front-end (seção Comparativo).
    """
    if a.ndim != 2:
        raise ValueError("A equalização de histograma só funciona com imagens em escala de cinza.")
    histograma = np.bincount(a.ravel(), minlength=NIVEL_MAXIMO + 1)
    probabilidade = histograma / a.size
    cdf = np.cumsum(probabilidade)
    tabela = limitar_uint8(NIVEL_MAXIMO * cdf)
    return Resultado(saida=tabela[a])


# ============================================================================
# FATIAMENTO POR INTENSIDADE
# ============================================================================


def fatiamento_intensidade(a: np.ndarray, faixa_a: float, faixa_b: float, preservar_fundo: bool) -> Resultado:
    """Destaca os pixels com intensidade em [A, B].

      dentro da faixa  -> 255 (branco, destaque)
      fora da faixa    -> mantém o valor original (se preservar_fundo) ou vira 0 (preto)

    Se o usuário inverter A e B, trocamos de lugar para a faixa continuar válida.
    """
    inferior, superior = min(faixa_a, faixa_b), max(faixa_a, faixa_b)
    dentro = (a >= inferior) & (a <= superior)
    fundo = a if preservar_fundo else np.zeros_like(a)
    return Resultado(saida=np.where(dentro, NIVEL_MAXIMO, fundo).astype(np.uint8))
