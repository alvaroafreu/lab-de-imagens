# Lab de Imagens

Software de processamento digital de imagens (UFPB, Introdução ao Processamento Digital de
Imagens). Interface em Python com [NiceGUI](https://nicegui.io) e todos os cálculos
implementados à mão com NumPy, sem funções prontas de processamento de imagem.

## Como rodar

1. Instale o Python 3.10 ou mais novo.
2. Abra a pasta no VS Code e, no terminal:

```
python -m venv .venv
.venv\Scripts\activate        # Windows
source .venv/bin/activate     # Linux / macOS
pip install -r requirements.txt
python app.py
```

O navegador abre sozinho em `http://localhost:8080`.

Para conferir o back-end sem abrir a interface: `python testes/teste_backend.py`.

## Estrutura

```
app.py                  interface (telas, menus, gráficos, animações)
backend/
  __init__.py           função processar() e tabela que liga cada processo à sua função
  utilitarios.py        ferramentas compartilhadas (arredondar, filtrar com kernel...)
  canais.py             decomposição RGB, decomposição HSV
  intensidade.py        limiarização, logarítmica, potência (gama), equalização, fatiamento
  suavizacao.py         média gaussiana, mediana, mínimo, máximo, mediana adaptativa
  realce.py             máscara de aguçamento, Laplaciano, Sobel
  frequencia.py         gaussiano e Butterworth (passa-baixa e passa-alta)
  ruido.py              gaussiano, sal, pimenta, sal e pimenta
testes/teste_backend.py verificações automáticas de cada processo
```

Cada função do back-end tem um comentário explicando o que faz, a fórmula e o porquê dos
valores escolhidos. Para achar um processo, abra o arquivo da categoria dele.

## Decisões de projeto (úteis para responder perguntas)

| Decisão | Motivo |
|---|---|
| Em imagem RGB, cada canal é processado separado (exceto RGB, HSV e equalização) | Regra simples e comum em PDI; a equalização é desativada em cor porque equalizar cada canal distorce as cores |
| Bordas espelhadas nos filtros espaciais (`reflect`) | Preencher com zeros escureceria as bordas |
| Janelas sempre ímpares, mínimo 3 | Precisa existir um pixel central |
| Filtros de frequência: imagem ampliada ao dobro, com espelhamento | Evita o erro de circularidade da FFT sem escurecer as bordas |
| Passa-alta = 1 − passa-baixa | Para o Butterworth é idêntico a 1/(1+(D0/D)^2n) e evita divisão por zero |
| Log: c padrão = 255/log(256) ≈ 46 | Faz o branco continuar em 255 e usa toda a faixa de saída |
| Potência: r normalizado em [0,1] antes de elevar a gama | Mantém 0 e 1 fixos; só os tons intermediários mudam |
| Aguçamento: borrado por média simples | O tamanho da janela controla direto o quanto borra, sem parâmetro extra |
| Laplaciano: kernel de 1 com centro −(n²−1) e c = −1 | Soma zero; para n = 3 é o Laplaciano com diagonais do livro |
| Sobel de janela maior: suavização binomial × derivada | Mesmo "Sobel estendido" do OpenCV |
| Mediana adaptativa: algoritmo de Gonzalez & Woods | Se a janela chega a Smax sem resolver, o pixel é mantido |
| Luminância (para o espectro e as estatísticas): 0,299 R + 0,587 G + 0,114 B | Norma ITU-R BT.601, padrão do Pillow e do OpenCV |
| Ruído: probabilidades em porcentagem na tela, divididas por 100 no back-end | Mais fácil de ler na interface |

## Como o front-end chama o back-end

```python
from backend import processar
resultado = processar("sobel", imagem_pillow, {"janela": 3})
resultado["saida"]    # imagem Pillow
resultado["extras"]   # [(título, imagem Pillow), ...]
```
