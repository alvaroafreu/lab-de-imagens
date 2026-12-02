"""
CANAIS DE COR: decomposição RGB e decomposição HSV.

Ambas só fazem sentido em imagens coloridas. Cada uma devolve TRÊS imagens em
tons de cinza (8 bits): a primeira é a "saída" principal e as outras duas vão para
as "imagens acessórias" do front-end.
"""
from __future__ import annotations

import numpy as np

from .utilitarios import NIVEL_MAXIMO, Resultado, limitar_uint8


def _exigir_colorida(a: np.ndarray, nome: str) -> None:
    if a.ndim != 3:
        raise ValueError(f"{nome} só funciona com imagens coloridas (RGB).")


# ============================================================================
# DECOMPOSIÇÃO EM COMPONENTES RGB
# ============================================================================


def decompor_rgb(a: np.ndarray) -> Resultado:
    """Separa a imagem nos canais Vermelho, Verde e Azul.

    Cada pixel RGB é um trio (R, G, B) com valores de 0 a 255. Pegar o plano 0, 1 ou 2
    da matriz altura x largura x 3 dá uma imagem em tons de cinza: quanto mais claro o
    ponto, mais daquela cor ele tem.
    """
    _exigir_colorida(a, "A decomposição RGB")
    vermelho, verde, azul = a[..., 0], a[..., 1], a[..., 2]
    return Resultado(
        saida=vermelho.copy(),
        extras=[("Canal G (verde)", verde.copy()), ("Canal B (azul)", azul.copy())],
    )


# ============================================================================
# DECOMPOSIÇÃO EM COMPONENTES HSV
# ============================================================================


def rgb_para_hsv(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Converte RGB (0..255) em H (graus, 0..360), S (0..1) e V (0..1).

    V (valor)      = o maior entre R, G e B -> o brilho da cor.
    S (saturação)  = (maior - menor) / maior -> 0 = cinza, 1 = cor pura.
    H (matiz)      = posição na roda de cores. Cada cor dominante ocupa um setor de 120
                     graus (vermelho em 0, verde em 120, azul em 240) e a diferença entre
                     as outras duas cores desloca o ângulo dentro de um setor de 60 graus.
    """
    rgb = a.astype(np.float64) / NIVEL_MAXIMO  # normaliza para [0, 1]
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]

    maior = rgb.max(axis=-1)
    menor = rgb.min(axis=-1)
    diferenca = maior - menor

    # Divisões por zero acontecem em pixels cinza (diferença = 0) e pretos (maior = 0).
    # Nesses casos definimos S = 0 e H = 0, que é a convenção usual.
    with np.errstate(divide="ignore", invalid="ignore"):
        saturacao = np.where(maior > 0, diferenca / maior, 0.0)
        h_vermelho = ((g - b) / diferenca) % 6   # maior == R
        h_verde = (b - r) / diferenca + 2        # maior == G
        h_azul = (r - g) / diferenca + 4         # maior == B

    matiz = np.where(maior == r, h_vermelho, np.where(maior == g, h_verde, h_azul))
    matiz = np.where(diferenca == 0, 0.0, matiz) * 60.0  # cada unidade vale 60 graus
    return matiz, saturacao, maior


def decompor_hsv(a: np.ndarray) -> Resultado:
    """Separa a imagem em Matiz (H), Saturação (S) e Valor (V), cada um em tons de cinza.

    Para exibir como imagem de 8 bits, cada canal é reescalado para 0..255:
      H: graus 0..360 -> multiplica por 255/360 (assim o ciclo inteiro ocupa a faixa toda)
      S e V: já estão em 0..1 -> multiplica por 255
    """
    _exigir_colorida(a, "A decomposição HSV")
    matiz, saturacao, valor = rgb_para_hsv(a)
    return Resultado(
        saida=limitar_uint8(matiz * NIVEL_MAXIMO / 360.0),
        extras=[
            ("Saturação (S)", limitar_uint8(saturacao * NIVEL_MAXIMO)),
            ("Valor (V)", limitar_uint8(valor * NIVEL_MAXIMO)),
        ],
    )
