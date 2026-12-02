"""
FILTROS DE FREQUÊNCIA: passa-baixa e passa-alta, gaussiano e Butterworth.

Ideia: toda imagem é a soma de variações LENTAS (áreas lisas = baixas frequências) e
RÁPIDAS (bordas e texturas = altas frequências). A Transformada de Fourier separa essas
componentes; multiplicamos o espectro por uma função H(u, v) que deixa passar umas e corta
outras, e voltamos para a imagem.

    passa-baixa: deixa as lentas  -> borra
    passa-alta : deixa as rápidas -> destaca bordas

Em imagens RGB cada canal é filtrado separadamente.
"""
from __future__ import annotations

import numpy as np

from .utilitarios import Resultado, limitar_uint8, para_cinza, por_canal, reescalar_0_255


# ----------------------------------------------------------------------------
# Funções de transferência H(D). D é a distância do ponto ao centro do espectro.
# ----------------------------------------------------------------------------


def _h_gaussiano_baixa(distancia: np.ndarray, corte: float) -> np.ndarray:
    """H = exp(-D^2 / (2 * D0^2)). Em D = D0 vale ~0,61; desce suavemente, sem cortes secos."""
    return np.exp(-(distancia ** 2) / (2.0 * corte ** 2))


def _h_butterworth_baixa(distancia: np.ndarray, corte: float, ordem: float) -> np.ndarray:
    """H = 1 / (1 + (D / D0)^(2n)). Em D = D0 vale exatamente 0,5.

    A ordem n controla a brusquidão do corte: n baixo = transição suave (parecido com o
    gaussiano); n alto = corte quase seco, que pode criar ondulações "fantasma" (efeito de
    anel) ao redor das bordas.
    """
    return 1.0 / (1.0 + (distancia / corte) ** (2.0 * ordem))


def _distancia_ao_centro(linhas: int, colunas: int) -> np.ndarray:
    """D(u, v): distância de cada ponto do espectro (já centralizado) ao seu centro."""
    u = np.arange(linhas) - linhas / 2.0
    v = np.arange(colunas) - colunas / 2.0
    return np.sqrt(u[:, None] ** 2 + v[None, :] ** 2)


# ----------------------------------------------------------------------------
# Pipeline comum
# ----------------------------------------------------------------------------


def _com_margem(canal: np.ndarray) -> np.ndarray:
    """Dobra o tamanho da imagem (altura x 2, largura x 2) espelhando as bordas.

    Por quê: a FFT trata a imagem como se ela se repetisse infinitamente. Sem margem, o lado
    direito "gruda" no esquerdo e o filtro mistura bordas opostas (erro de circularidade).
    O livro manda dobrar o tamanho (padding) para evitar isso. Preenchemos com o espelho da
    imagem, e não com zeros, para o filtro passa-baixa não escurecer as bordas.
    """
    altura, largura = canal.shape
    return np.pad(canal.astype(np.float64), ((0, altura), (0, largura)), mode="symmetric")


def _filtrar_canal(canal: np.ndarray, construir_h, passa_alta: bool) -> np.ndarray:
    """FFT 2D -> centraliza -> multiplica por H -> descentraliza -> FFT inversa -> recorta."""
    altura, largura = canal.shape
    ampliado = _com_margem(canal)
    espectro = np.fft.fftshift(np.fft.fft2(ampliado))      # fftshift põe a frequência zero no centro
    h = construir_h(_distancia_ao_centro(*ampliado.shape))
    if passa_alta:
        # Passa-alta = 1 - passa-baixa. Para o Butterworth isso é idêntico à fórmula
        # 1 / (1 + (D0/D)^(2n)), e evita dividir por zero em D = 0.
        h = 1.0 - h
    filtrado = np.fft.ifft2(np.fft.ifftshift(espectro * h))
    return np.real(filtrado)[:altura, :largura]             # descarta a margem


def _espectro_log(a: np.ndarray) -> np.ndarray:
    """Imagem do espectro de magnitude, em escala logarítmica, só para visualização.

    Usamos log(1 + |F|) porque a frequência zero é milhares de vezes maior que o resto; sem o
    log só o ponto central apareceria. Em imagens RGB usamos o brilho (tons de cinza).
    """
    ampliado = _com_margem(para_cinza(a))
    espectro = np.fft.fftshift(np.fft.fft2(ampliado))
    return reescalar_0_255(np.log1p(np.abs(espectro)))


def _resultado(a: np.ndarray, construir_h, passa_alta: bool) -> Resultado:
    filtrada = por_canal(a, lambda c: _filtrar_canal(c, construir_h, passa_alta))
    # limitar_uint8 trunca negativos em 0. No passa-alta o fundo vira preto e só as bordas
    # (positivas) aparecem, como nas figuras do livro.
    return Resultado(
        saida=limitar_uint8(filtrada),
        extras=[("Espectro de magnitude (log)", _espectro_log(a))],
    )


# ============================================================================
# FILTROS PASSA-BAIXA E PASSA-ALTA GAUSSIANOS
# ============================================================================


def filtro_gaussiano_frequencia(a: np.ndarray, passa_alta: bool, corte: float) -> Resultado:
    """Filtro gaussiano no domínio da frequência.

    corte (D0) é a frequência de corte, medida em amostras do espectro ampliado: valores
    pequenos deixam passar só o mais liso; valores grandes deixam passar quase tudo.
    """
    return _resultado(a, lambda d: _h_gaussiano_baixa(d, corte), passa_alta)


# ============================================================================
# FILTROS PASSA-BAIXA E PASSA-ALTA DE BUTTERWORTH
# ============================================================================


def filtro_butterworth_frequencia(a: np.ndarray, passa_alta: bool, corte: float, ordem: float) -> Resultado:
    """Filtro de Butterworth no domínio da frequência (corte D0 e ordem n)."""
    return _resultado(a, lambda d: _h_butterworth_baixa(d, corte, ordem), passa_alta)
