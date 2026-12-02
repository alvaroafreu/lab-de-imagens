"""
Testes do back-end. Rode a partir da pasta do projeto:

    python testes/teste_backend.py

Cada teste confere uma propriedade que o processo DEVE ter (por exemplo: a limiarização só
produz 0 e 255; o filtro de mediana reduz o ruído sal e pimenta). Se algo quebrar, o erro
aponta qual processo falhou.
"""
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from backend import REGISTRO, processar  # noqa: E402
from backend import canais, frequencia, intensidade, realce, ruido, suavizacao  # noqa: E402

rng = np.random.default_rng(1)


def imagem_cinza(h=120, w=160):
    y, x = np.mgrid[0:h, 0:w]
    a = 40 + 170 * x / w
    a[30:70, 40:90] = 230
    a[80:110, 100:150] = 20
    return a.astype(np.uint8)


def imagem_colorida(h=120, w=160):
    g = imagem_cinza(h, w)
    return np.stack([g, np.flip(g, axis=1), (g // 2 + 60).astype(np.uint8)], axis=-1)


def eqm(a, b):
    return float(np.mean((a.astype(float) - b.astype(float)) ** 2))


PARAMS = {
    "rgb": {}, "hsv": {}, "equaliza": {},
    "limiar": {"k": 128}, "log": {"c": 46}, "potencia": {"c": 1, "gama": 0.5},
    "fatia": {"faixa": {"min": 80, "max": 170}, "preservar": True},
    "gauss": {"sigma": 1.5, "janela": 7}, "mediana": {"janela": 5}, "minimo": {"janela": 5},
    "maximo": {"janela": 5}, "mediana_adapt": {"smax": 7},
    "agucamento": {"k": 1, "janela": 5}, "laplaciano": {"janela": 3}, "sobel": {"janela": 3},
    "gauss_freq": {"tipo": "Passa-baixa", "corte": 30},
    "butterworth": {"tipo": "Passa-alta", "corte": 30, "ordem": 2},
    "ruido_gauss": {"sigma": 20, "media": 0}, "sal": {"ps": 5}, "pimenta": {"pp": 5},
    "sal_pimenta": {"ps": 3, "pp": 3},
}
SO_COR, SO_CINZA = {"rgb", "hsv"}, {"equaliza"}


def teste_todos_rodam():
    """Os 21 processos rodam e devolvem imagens de 8 bits do tamanho certo."""
    assert set(PARAMS) == set(REGISTRO), "falta algum processo nos testes"
    for nome, mk in (("cinza", imagem_cinza), ("colorida", imagem_colorida)):
        a = mk()
        img = Image.fromarray(a)
        for pid, p in PARAMS.items():
            if (nome == "cinza" and pid in SO_COR) or (nome == "colorida" and pid in SO_CINZA):
                try:
                    processar(pid, img, p)
                except ValueError:
                    continue
                raise AssertionError(f"{pid} deveria recusar imagem {nome}")
            r = processar(pid, img, p)
            assert r["saida"].size == img.size, f"{pid} ({nome}): tamanho mudou"
            assert r["saida"].mode in ("L", "RGB"), f"{pid} ({nome}): modo inesperado"


def teste_canais():
    a = imagem_colorida()
    r = canais.decompor_rgb(a)
    assert np.array_equal(r.saida, a[..., 0]) and np.array_equal(r.extras[1][1], a[..., 2])
    # HSV: V = maior canal; cinza puro tem saturação 0 e matiz 0
    h, s, v = canais.rgb_para_hsv(a)
    assert np.allclose(v * 255, a.max(axis=-1))
    cinza = np.stack([imagem_cinza()] * 3, axis=-1)
    h, s, v = canais.rgb_para_hsv(cinza)
    assert s.max() == 0 and h.max() == 0
    # cores puras: vermelho = 0 graus, verde = 120, azul = 240
    puras = np.array([[[255, 0, 0], [0, 255, 0], [0, 0, 255]]], dtype=np.uint8)
    assert np.allclose(canais.rgb_para_hsv(puras)[0], [[0, 120, 240]])


def teste_intensidade():
    a = imagem_cinza()
    assert set(np.unique(intensidade.limiarizacao(a, 128).saida)) <= {0, 255}
    assert intensidade.transformacao_logaritmica(np.array([[255]], np.uint8), 255 / np.log(256)).saida[0, 0] == 255
    assert intensidade.transformacao_logaritmica(np.array([[0]], np.uint8), 46).saida[0, 0] == 0
    assert np.array_equal(intensidade.transformacao_potencia(a, 1, 1).saida, a)
    assert intensidade.transformacao_potencia(a, 1, 0.4).saida.mean() > a.mean()   # gama < 1 clareia
    assert intensidade.transformacao_potencia(a, 1, 2.5).saida.mean() < a.mean()   # gama > 1 escurece
    escura = (a * 0.25).astype(np.uint8)
    eq = intensidade.equalizacao_histograma(escura).saida
    assert eq.std() > escura.std() and eq.max() == 255
    f = intensidade.fatiamento_intensidade(a, 80, 170, preservar_fundo=False).saida
    assert set(np.unique(f)) <= {0, 255}
    f2 = intensidade.fatiamento_intensidade(a, 80, 170, preservar_fundo=True).saida
    fora = (a < 80) | (a > 170)
    assert np.array_equal(f2[fora], a[fora])


def teste_suavizacao():
    a = imagem_cinza()
    ruidosa = ruido.ruido_sal_e_pimenta(a, 5, 5, semente=3).saida
    # mediana e mediana adaptativa devem aproximar da original
    assert eqm(suavizacao.filtro_mediana(ruidosa, 3).saida, a) < eqm(ruidosa, a) / 3
    assert eqm(suavizacao.filtro_mediana_adaptativa(ruidosa, 7).saida, a) < eqm(ruidosa, a) / 3
    # mínimo <= original <= máximo, em todos os pixels
    assert (suavizacao.filtro_minimo(a, 5).saida <= a).all() and (suavizacao.filtro_maximo(a, 5).saida >= a).all()
    # média gaussiana: conserva o brilho médio e reduz a variação local
    g = suavizacao.filtro_media_gaussiana(ruido.ruido_gaussiano(a, 20, 0, semente=2).saida, 2, 9).saida
    assert abs(float(g.mean()) - float(a.mean())) < 3
    assert np.abs(np.diff(g.astype(float), axis=1)).mean() < np.abs(np.diff(a.astype(float), axis=1)).mean() + 3
    assert abs(suavizacao.kernel_gaussiano(7, 1.5).sum() - 1) < 1e-12
    # imagem constante continua constante (bordas espelhadas, sem moldura escura)
    c = np.full((30, 40), 100, np.uint8)
    assert (suavizacao.filtro_media_gaussiana(c, 2, 9).saida == 100).all()
    # mediana adaptativa em imagem sem ruído não deve mudar nada
    assert np.array_equal(suavizacao.filtro_mediana_adaptativa(c, 7).saida, c)


def teste_realce():
    a = imagem_cinza()
    assert np.array_equal(realce.mascara_agucamento(a, 0, 5).saida, a)           # k = 0: não muda
    c = np.full((30, 40), 100, np.uint8)
    assert (realce.gradiente_sobel(c, 3).saida == 0).all()
    assert (realce.kernel_laplaciano(3) == np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]])).all()
    gx, _ = realce.kernels_sobel(3)
    assert (gx == np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]])).all()
    assert (realce.realce_laplaciano(c, 3).saida == 100).all()                  # área lisa não muda
    # aguçar aumenta o contraste local numa borda
    borda = np.zeros((20, 40), np.uint8)
    borda[:, 20:] = 150
    assert realce.mascara_agucamento(borda, 1, 3).saida.max() > 150


def teste_frequencia():
    a = imagem_cinza()
    c = np.full((30, 40), 100, np.uint8)
    assert (np.abs(frequencia.filtro_gaussiano_frequencia(c, False, 20).saida.astype(int) - 100) <= 1).all()
    assert frequencia.filtro_butterworth_frequencia(c, True, 20, 2).saida.max() <= 1   # passa-alta de constante = 0
    ruidosa = ruido.ruido_gaussiano(a, 25, 0, semente=5).saida
    for fn in (lambda x: frequencia.filtro_gaussiano_frequencia(x, False, 25),
               lambda x: frequencia.filtro_butterworth_frequencia(x, False, 25, 2)):
        assert eqm(fn(ruidosa).saida, a) < eqm(ruidosa, a)                           # passa-baixa limpa
    alta = frequencia.filtro_gaussiano_frequencia(a, True, 25).saida
    assert alta.mean() < a.mean() / 2                                                 # só sobram as bordas
    # Butterworth: valor de H em D = D0 é 0,5
    assert abs(frequencia._h_butterworth_baixa(np.array([30.0]), 30, 3)[0] - 0.5) < 1e-12


def teste_ruido():
    a = np.full((200, 200), 128, np.uint8)
    for ps in (2, 10, 30):
        frac = (ruido.ruido_sal(a, ps, semente=1).saida == 255).mean()
        assert abs(frac - ps / 100) < 0.01
        frac = (ruido.ruido_pimenta(a, ps, semente=1).saida == 0).mean()
        assert abs(frac - ps / 100) < 0.01
    r = ruido.ruido_sal_e_pimenta(a, 10, 20, semente=4).saida
    assert abs((r == 255).mean() - 0.10) < 0.01 and abs((r == 0).mean() - 0.20) < 0.01
    g = ruido.ruido_gaussiano(a, 15, 0, semente=2).saida.astype(float)
    assert abs(g.std() - 15) < 1 and abs(g.mean() - 128) < 1
    assert abs(ruido.ruido_gaussiano(a, 5, 20, semente=2).saida.mean() - 148) < 1  # média desloca o brilho


def teste_desempenho():
    """Pior caso razoável: imagem 640 x 420 colorida."""
    img = Image.fromarray(np.stack([imagem_cinza(420, 640)] * 3, axis=-1))
    for pid, p in [("mediana", {"janela": 21}), ("mediana_adapt", {"smax": 31}), ("gauss", {"sigma": 5, "janela": 21}),
                   ("butterworth", {"tipo": "Passa-baixa", "corte": 40, "ordem": 3}), ("sobel", {"janela": 7})]:
        t = time.time()
        processar(pid, img, p)
        print(f"    {pid:14s} {time.time() - t:5.2f} s")


if __name__ == "__main__":
    testes = [v for k, v in sorted(globals().items()) if k.startswith("teste_")]
    for t in testes:
        t()
        print(f"OK  {t.__name__}")
    print(f"\n{len(testes)} grupos de testes passaram.")
