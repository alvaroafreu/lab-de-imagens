"""
REALCE E BORDAS: máscara de aguçamento, Laplaciano e gradiente de Sobel.

Todos usam filtragem espacial (kernel deslizando pela imagem). Em imagens RGB cada
canal é processado separadamente.
"""
from __future__ import annotations

import numpy as np

from .utilitarios import (
    Resultado, filtrar_espacial, janela_impar, limitar_uint8, por_canal, reescalar_0_255,
)


# ============================================================================
# MÁSCARA DE AGUÇAMENTO (unsharp masking / high-boost)
# ============================================================================


def mascara_agucamento(a: np.ndarray, ganho: float, janela: int) -> Resultado:
    """g = f + k * (f - f_borrada)

      1. Borra a imagem (f_borrada).
      2. "máscara" = f - f_borrada: sobram só os detalhes finos e as bordas.
      3. Soma a máscara de volta, multiplicada pelo ganho k.

    k = 1 é o aguçamento clássico (unsharp masking); k > 1 é o "high-boost", mais forte;
    k = 0 não altera a imagem.

    O borramento usa média simples (todos os pesos iguais) na janela escolhida. Escolhi a
    média, e não a gaussiana, porque assim o tamanho da janela controla diretamente o
    quanto se borra, sem um segundo parâmetro (sigma) além do ganho pedido no projeto.
    """
    n = janela_impar(janela)
    kernel_media = np.ones((n, n)) / (n * n)

    def agucar(canal: np.ndarray) -> np.ndarray:
        f = canal.astype(np.float64)
        borrada = filtrar_espacial(canal, kernel_media)
        return f + ganho * (f - borrada)

    return Resultado(saida=limitar_uint8(por_canal(a, agucar)))


# ============================================================================
# REALCE POR LAPLACIANO
# ============================================================================


def kernel_laplaciano(n: int) -> np.ndarray:
    """Todos os pesos valem 1, exceto o central, que vale -(n*n - 1).

    A soma dá zero (em regiões lisas o resultado é 0). Para n = 3 é o Laplaciano
    clássico com diagonais do livro-texto: vizinhos = 1 e centro = -8. Para janelas
    maiores o raciocínio é o mesmo: "soma dos vizinhos menos (quantidade de vizinhos) x pixel".
    """
    kernel = np.ones((n, n))
    kernel[n // 2, n // 2] = -(n * n - 1)
    return kernel


def realce_laplaciano(a: np.ndarray, janela: int) -> Resultado:
    """g = f + c * Laplaciano(f), com c = -1.

    O Laplaciano mede quão rápido o brilho muda em volta do pixel: zero em áreas lisas e
    valores fortes em bordas. Como o centro do nosso kernel é NEGATIVO, o livro manda usar
    c = -1 (subtrair o Laplaciano) para que as bordas fiquem mais fortes, e não mais fracas.

    O "Laplaciano ajustado" (imagem acessória) é o Laplaciano bruto reescalado para 0..255,
    só para poder ser visto, já que ele tem valores negativos.
    """
    n = janela_impar(janela)
    kernel = kernel_laplaciano(n)
    laplaciano = por_canal(a, lambda c: filtrar_espacial(c, kernel))
    realcada = a.astype(np.float64) - laplaciano
    return Resultado(
        saida=limitar_uint8(realcada),
        extras=[("Laplaciano (ajustado)", reescalar_0_255(laplaciano))],
    )


# ============================================================================
# GRADIENTE DE SOBEL
# ============================================================================


def _linha_binomial(tamanho: int) -> np.ndarray:
    """Linha do triângulo de Pascal com `tamanho` elementos: [1], [1,1], [1,2,1], [1,3,3,1]..."""
    linha = np.array([1.0])
    for _ in range(tamanho - 1):
        linha = np.convolve(linha, [1.0, 1.0])
    return linha


def kernels_sobel(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Kernels Gx e Gy do Sobel de tamanho n x n.

    Sobel = suavização numa direção x derivada na outra.
      suavização  : linha binomial de n elementos        (n = 3 -> [1, 2, 1])
      derivada    : binomial de n-2 elementos * [-1,0,1] (n = 3 -> [-1, 0, 1])
    Para n = 3 resulta no Sobel clássico:
      Gx = [[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]
    Para n = 5, 7... é o "Sobel estendido" (o mesmo usado pelo OpenCV).
    """
    suavizacao = _linha_binomial(n)
    derivada = np.convolve(_linha_binomial(n - 2), [-1.0, 0.0, 1.0])
    gx = np.outer(suavizacao, derivada)  # derivada na horizontal, suavização na vertical
    return gx, gx.T


def gradiente_sobel(a: np.ndarray, janela: int) -> Resultado:
    """Magnitude do gradiente: |grad f| = raiz(Gx^2 + Gy^2).

    Gx detecta mudanças na horizontal (bordas verticais) e Gy na vertical (bordas
    horizontais). A magnitude junta as duas: bordas fortes ficam claras, áreas lisas ficam escuras.

    Os valores brutos passam de 255, então reescalamos para 0..255 só para exibir.
    Gx e Gy têm sinal; nas imagens acessórias mostramos o valor absoluto (a intensidade da
    borda, sem importar se ela vai de claro para escuro ou o contrário).
    """
    n = janela_impar(janela)
    kernel_x, kernel_y = kernels_sobel(n)
    gx = por_canal(a, lambda c: filtrar_espacial(c, kernel_x))
    gy = por_canal(a, lambda c: filtrar_espacial(c, kernel_y))
    magnitude = np.hypot(gx, gy)
    return Resultado(
        saida=reescalar_0_255(magnitude),
        extras=[
            ("Gradiente em x (Gx)", reescalar_0_255(np.abs(gx))),
            ("Gradiente em y (Gy)", reescalar_0_255(np.abs(gy))),
        ],
    )
