"""
SUAVIZAÇÃO E LIMPEZA: filtros espaciais que olham a vizinhança de cada pixel.

A "janela" é um quadrado n x n centrado no pixel. O usuário escolhe n (sempre ímpar,
mínimo 3). Em imagens RGB cada canal é filtrado separadamente.
"""
from __future__ import annotations

import numpy as np

from .utilitarios import (
    LIMITE_ELEMENTOS_BLOCO, Resultado, filtrar_espacial, janela_impar,
    janelas_deslizantes, limitar_uint8, por_canal,
)


# ============================================================================
# FILTRO DE MÉDIA GAUSSIANA
# ============================================================================


def kernel_gaussiano(n: int, sigma: float) -> np.ndarray:
    """Kernel n x n com pesos w(i, j) = K * exp(-(i^2 + j^2) / (2 * sigma^2)).

    (i, j) é a distância ao centro. K é só uma constante escolhida para que a soma dos
    pesos seja 1: assim o filtro não clareia nem escurece a imagem, apenas borra.
    """
    raio = n // 2
    eixo = np.arange(-raio, raio + 1)
    x, y = np.meshgrid(eixo, eixo)
    pesos = np.exp(-(x ** 2 + y ** 2) / (2.0 * sigma ** 2))
    return pesos / pesos.sum()


def filtro_media_gaussiana(a: np.ndarray, sigma: float, janela: int) -> Resultado:
    """Borra com média ponderada: vizinhos próximos pesam mais que os distantes.

    sigma controla o quanto borra; a janela precisa ser grande o bastante para conter a
    gaussiana (regra prática: n >= 6*sigma + 1). Janela pequena com sigma grande "corta"
    a gaussiana e o resultado vira praticamente uma média simples.
    """
    kernel = kernel_gaussiano(janela_impar(janela), sigma)
    return Resultado(saida=limitar_uint8(por_canal(a, lambda c: filtrar_espacial(c, kernel))))


# ============================================================================
# FILTRO DE MEDIANA
# ============================================================================


def _mediana_canal(canal: np.ndarray, n: int) -> np.ndarray:
    janelas = janelas_deslizantes(canal, n)
    altura, largura = canal.shape
    posicao_do_meio = (n * n) // 2   # n*n é ímpar, então existe um elemento exatamente no meio
    saida = np.empty_like(canal)
    linhas_por_bloco = max(1, LIMITE_ELEMENTOS_BLOCO // (largura * n * n))
    for inicio in range(0, altura, linhas_por_bloco):
        bloco = janelas[inicio:inicio + linhas_por_bloco].reshape(-1, largura, n * n)
        # partition coloca o elemento do meio na posição certa sem ordenar tudo (mais rápido)
        saida[inicio:inicio + linhas_por_bloco] = np.partition(bloco, posicao_do_meio, axis=2)[..., posicao_do_meio]
    return saida


def filtro_mediana(a: np.ndarray, janela: int) -> Resultado:
    """Cada pixel vira a mediana (valor do meio, em ordem crescente) da sua janela.

    É um filtro NÃO linear (não é uma convolução). Pontos isolados muito diferentes
    dos vizinhos, como no ruído sal e pimenta, nunca chegam ao meio da ordenação e por
    isso são descartados, sem borrar as bordas tanto quanto a média.
    """
    n = janela_impar(janela)
    return Resultado(saida=por_canal(a, lambda c: _mediana_canal(c, n)))


# ============================================================================
# FILTRO DE MÍNIMO e FILTRO DE MÁXIMO
# ============================================================================


def _extremo_canal(canal: np.ndarray, n: int, funcao) -> np.ndarray:
    """Mínimo ou máximo da janela n x n.

    Como o mínimo (e o máximo) de um quadrado é o mínimo dos mínimos de cada linha,
    fazemos em duas etapas, uma janela 1 x n e depois n x 1. É o mesmo resultado, só que
    com n + n comparações por pixel em vez de n * n.
    """
    preenchida = np.pad(canal, n // 2, mode="reflect")
    por_linhas = funcao(np.lib.stride_tricks.sliding_window_view(preenchida, n, axis=0), axis=-1)
    return funcao(np.lib.stride_tricks.sliding_window_view(por_linhas, n, axis=1), axis=-1)


def filtro_minimo(a: np.ndarray, janela: int) -> Resultado:
    """Cada pixel vira o MENOR valor da janela: escurece, aumenta as áreas escuras e
    elimina pontos claros isolados (ruído "sal")."""
    n = janela_impar(janela)
    return Resultado(saida=por_canal(a, lambda c: _extremo_canal(c, n, np.min)))


def filtro_maximo(a: np.ndarray, janela: int) -> Resultado:
    """Cada pixel vira o MAIOR valor da janela: clareia, aumenta as áreas claras e
    elimina pontos escuros isolados (ruído "pimenta")."""
    n = janela_impar(janela)
    return Resultado(saida=por_canal(a, lambda c: _extremo_canal(c, n, np.max)))


# ============================================================================
# FILTRO ADAPTATIVO DE MEDIANA
# ============================================================================

# Quantos pixels pendentes processamos de uma vez (evita estourar a memória em janelas grandes).
PIXELS_POR_LOTE = 20_000


def _mediana_adaptativa_canal(canal: np.ndarray, janela_maxima: int) -> np.ndarray:
    """Algoritmo de Gonzalez & Woods (seção 5.3.3), vetorizado.

    Para cada pixel z, com a janela começando em 3 x 3:
      Nível A:  A1 = zmed - zmin     A2 = zmed - zmax
                se A1 > 0 e A2 < 0  -> a mediana NÃO é um extremo (não é ruído): vá ao nível B
                senão               -> aumente a janela (+2) e repita; se passar de Smax, saída = z
      Nível B:  B1 = z - zmin        B2 = z - zmax
                se B1 > 0 e B2 < 0  -> o pixel NÃO é um extremo: saída = z (preserva o detalhe)
                senão               -> o pixel parece ruído: saída = zmed

    Só os pixels "pendentes" (que ainda precisam de janela maior) continuam sendo
    calculados, por isso a maioria, que se resolve em 3 x 3, é muito rápida.
    """
    altura, largura = canal.shape
    raio_maximo = janela_maxima // 2
    preenchida = np.pad(canal, raio_maximo, mode="reflect")
    saida = canal.copy()  # pixels que nunca se resolvem ficam como estão (z), como no algoritmo

    posicoes = np.arange(altura * largura)
    ys, xs = np.divmod(posicoes, largura)

    for n in range(3, janela_maxima + 1, 2):
        raio = n // 2
        deslocamento = np.arange(-raio, raio + 1)
        meio = (n * n) // 2
        ainda_pendentes = []
        for ini in range(0, len(ys), PIXELS_POR_LOTE):
            y = ys[ini:ini + PIXELS_POR_LOTE]
            x = xs[ini:ini + PIXELS_POR_LOTE]
            janelas = preenchida[
                (y + raio_maximo)[:, None, None] + deslocamento[None, :, None],
                (x + raio_maximo)[:, None, None] + deslocamento[None, None, :],
            ].reshape(len(y), n * n)
            z_min, z_max = janelas.min(axis=1), janelas.max(axis=1)
            z_med = np.partition(janelas, meio, axis=1)[:, meio]

            nivel_a_ok = (z_med > z_min) & (z_med < z_max)            # A1 > 0 e A2 < 0
            z = canal[y, x]
            nivel_b_ok = (z > z_min) & (z < z_max)                    # B1 > 0 e B2 < 0
            resolvido_y, resolvido_x = y[nivel_a_ok], x[nivel_a_ok]
            saida[resolvido_y, resolvido_x] = np.where(nivel_b_ok, z, z_med)[nivel_a_ok]

            ainda_pendentes.append(np.nonzero(~nivel_a_ok)[0] + ini)
        pendentes = np.concatenate(ainda_pendentes)
        ys, xs = ys[pendentes], xs[pendentes]
        if len(ys) == 0:
            break
    return saida


def filtro_mediana_adaptativa(a: np.ndarray, janela_maxima: int) -> Resultado:
    """Mediana que aumenta a janela só onde precisa, até o tamanho máximo Smax.

    Remove ruído sal e pimenta mesmo em densidades altas (onde a mediana comum falha)
    e preserva detalhes finos, porque pixels que não parecem ruído são mantidos.
    """
    smax = janela_impar(janela_maxima)
    return Resultado(saida=por_canal(a, lambda c: _mediana_adaptativa_canal(c, smax)))
