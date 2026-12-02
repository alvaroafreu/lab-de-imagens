"""
Funções de apoio usadas por todos os módulos do back-end.

Nenhuma delas é um "processo" da lista do projeto; são só ferramentas
(arredondar, converter, filtrar com um kernel...) que os processos reutilizam.

REGRA GERAL PARA IMAGENS COLORIDAS
----------------------------------
Os processos de intensidade, filtros espaciais, filtros de frequência e ruídos
são aplicados em CADA CANAL (R, G e B) separadamente, como se fossem três
imagens em tons de cinza. É a regra mais simples de explicar e a mais comum em
livros de PDI (Gonzalez & Woods). As únicas exceções são os processos que só
fazem sentido em um tipo de imagem: RGB e HSV (só coloridas) e equalização de
histograma (só cinza).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

# Imagens de 8 bits têm L = 256 níveis de intensidade (0 a 255), logo L - 1 = 255.
NIVEL_MAXIMO = 255

# Limite de elementos que guardamos na memória de uma só vez ao calcular a mediana.
# A mediana de uma janela 21 x 21 em uma imagem 640 x 420 precisaria de ~119 milhões
# de valores juntos; processar em blocos de 20 milhões mantém a memória baixa (~20 MB
# em uint8) sem deixar o cálculo lento.
LIMITE_ELEMENTOS_BLOCO = 20_000_000


@dataclass
class Resultado:
    """O que cada processo devolve para o front-end."""

    saida: np.ndarray                                        # imagem principal (uint8)
    extras: list[tuple[str, np.ndarray]] = field(default_factory=list)  # (título, imagem)


# ----------------------------------------------------------------------------
# Conversões e ajustes de intensidade
# ----------------------------------------------------------------------------


def limitar_uint8(a: np.ndarray) -> np.ndarray:
    """Arredonda para o inteiro mais próximo e satura em [0, 255].

    Várias operações (somas, ganhos, ruído) podem passar de 255 ou ficar abaixo de 0.
    Saturar (em vez de deixar "dar a volta" como o uint8 faria sozinho) é o que se
    espera de uma imagem: 300 vira branco (255), -20 vira preto (0).
    """
    return np.clip(np.rint(a), 0, NIVEL_MAXIMO).astype(np.uint8)


def reescalar_0_255(a: np.ndarray) -> np.ndarray:
    """Estica os valores para ocupar toda a faixa [0, 255] (mínimo -> 0, máximo -> 255).

    Usado só para VISUALIZAR resultados que não cabem em 0..255 por natureza, como o
    Laplaciano (tem valores negativos) ou o gradiente de Sobel.
    """
    a = a.astype(np.float64)
    minimo, maximo = a.min(), a.max()
    if maximo == minimo:  # imagem constante: não há o que esticar
        return np.zeros(a.shape, dtype=np.uint8)
    return limitar_uint8((a - minimo) / (maximo - minimo) * NIVEL_MAXIMO)


def para_cinza(a: np.ndarray) -> np.ndarray:
    """RGB -> tons de cinza (float). Se já for cinza, só converte o tipo.

    Pesos 0,299 / 0,587 / 0,114 (norma ITU-R BT.601): o olho humano percebe o verde
    como mais claro que o vermelho, e o vermelho como mais claro que o azul. É o mesmo
    padrão usado pelo Pillow e pelo OpenCV.
    """
    if a.ndim == 2:
        return a.astype(np.float64)
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def por_canal(a: np.ndarray, funcao):
    """Aplica `funcao` (que recebe uma matriz 2D) a cada canal e junta de volta.

    Imagem cinza (2D): chama a função uma vez. Imagem RGB (3D): chama três vezes.
    """
    if a.ndim == 2:
        return funcao(a)
    return np.stack([funcao(a[..., c]) for c in range(a.shape[2])], axis=-1)


# ----------------------------------------------------------------------------
# Janelas e filtragem espacial
# ----------------------------------------------------------------------------


def janela_impar(n) -> int:
    """Garante uma janela ímpar e de pelo menos 3.

    Janelas ímpares têm um pixel central, que é o que está sendo calculado.
    """
    n = int(round(n))
    if n % 2 == 0:
        n += 1
    return max(n, 3)


def filtrar_espacial(canal: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """Filtragem espacial: desliza o kernel pela imagem e, em cada posição, soma os
    produtos (kernel x vizinhança). Devolve float, sem arredondar nem saturar.

    É a "correlação" do livro-texto: o kernel é usado exatamente como está escrito
    (Sobel, Laplaciano...). Para kernels simétricos, é idêntica à convolução.

    Bordas: espelhamos a imagem (modo "reflect"). Preencher com zeros escureceria as
    bordas de qualquer filtro de média, criando uma moldura preta artificial.
    """
    kh, kw = kernel.shape
    rh, rw = kh // 2, kw // 2
    altura, largura = canal.shape
    preenchida = np.pad(canal.astype(np.float64), ((rh, rh), (rw, rw)), mode="reflect")
    saida = np.zeros((altura, largura), dtype=np.float64)
    for i in range(kh):
        for j in range(kw):
            if kernel[i, j] != 0:
                saida += kernel[i, j] * preenchida[i:i + altura, j:j + largura]
    return saida


def janelas_deslizantes(canal: np.ndarray, n: int) -> np.ndarray:
    """Vista (sem copiar) com a janela n x n de cada pixel: formato (altura, largura, n, n).

    Também espelha as bordas, pelo mesmo motivo de `filtrar_espacial`.
    """
    preenchida = np.pad(canal, n // 2, mode="reflect")
    return sliding_window_view(preenchida, (n, n))
