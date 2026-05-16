# Reconhecimento de Dígitos MNIST com TensorFlow/Keras

Projeto em Python para reconhecer números de `0` a `9` usando uma rede neural convolucional treinada com o dataset MNIST.

O projeto treina um modelo com TensorFlow/Keras, salva o modelo treinado no arquivo `modelo_mnist.keras` e permite testar imagens próprias colocadas na pasta `imagens`.

## Objetivo

Este projeto foi criado para uma atividade acadêmica de Inteligência Artificial. Ele demonstra, de forma prática, o fluxo completo de um modelo de classificação de imagens:

1. Carregar um dataset conhecido, o MNIST.
2. Pré-processar as imagens.
3. Criar uma rede neural convolucional.
4. Treinar o modelo.
5. Avaliar o desempenho com dados de teste.
6. Salvar o modelo treinado.
7. Carregar imagens externas.
8. Fazer previsões com o modelo salvo.

## Tecnologias Utilizadas

- Python
- TensorFlow
- Keras
- NumPy
- Pillow
- Dataset MNIST

## Sobre o Dataset MNIST

O MNIST é um dataset clássico de visão computacional. Ele contém imagens de dígitos escritos à mão, de `0` a `9`.

As imagens do MNIST possuem:

- Tamanho de `28x28` pixels.
- Apenas um canal de cor, pois são imagens em escala de cinza.
- Fundo escuro.
- Número claro no centro da imagem.

Por isso, as imagens próprias usadas neste projeto também são convertidas para esse formato antes da previsão.

## Estrutura do Projeto

```text
projeto_mnist/
│
├── treinar_modelo.py
├── prever_imagem.py
├── requirements.txt
├── modelo_mnist.keras
├── README.md
├── .gitignore
└── imagens/
    ├── exemplo.png
    ├── numero_0.png
    ├── numero_1.png
    ├── numero_2.png
    ├── numero_3.png
    ├── numero_4.png
    ├── numero_5.png
    ├── numero_6.png
    ├── numero_7.png
    ├── numero_8.png
    ├── numero_9.png
    ├── numero_2_fundo_claro.png
    └── numero_5_fundo_claro.png
```

## Descrição dos Arquivos

### `treinar_modelo.py`

Este arquivo é responsável por treinar a rede neural.

Ele faz as seguintes etapas:

- Carrega o dataset MNIST.
- Normaliza os pixels para a faixa de `0` a `1`.
- Ajusta o formato das imagens para `28x28x1`.
- Cria uma rede neural convolucional simples.
- Treina o modelo.
- Avalia o modelo nos dados de teste.
- Salva o modelo treinado em `modelo_mnist.keras`.

### `prever_imagem.py`

Este arquivo é responsável por usar o modelo treinado para prever números em imagens.

Ele faz as seguintes etapas:

- Carrega o arquivo `modelo_mnist.keras`.
- Recebe o nome ou caminho de uma imagem.
- Converte a imagem para escala de cinza.
- Redimensiona a imagem para `28x28`.
- Inverte as cores quando necessário.
- Normaliza os pixels para a faixa de `0` a `1`.
- Ajusta o formato para `1x28x28x1`.
- Faz a previsão com o modelo.
- Mostra no terminal o número previsto e a confiança.

### `requirements.txt`

Contém as bibliotecas necessárias para executar o projeto:

```text
tensorflow==2.21.0
numpy
pillow
```

### `modelo_mnist.keras`

Arquivo gerado após o treinamento. Ele contém o modelo treinado.

Se este arquivo não existir, execute primeiro:

```cmd
python treinar_modelo.py
```

### `imagens/`

Pasta onde ficam as imagens que serão testadas.

Você pode colocar suas próprias imagens nessa pasta, por exemplo:

```text
imagens/meu_numero.png
imagens/numero_5.png
imagens/teste_8.jpg
```

Formatos aceitos pelo script:

- `.png`
- `.jpg`
- `.jpeg`
- `.bmp`
- `.webp`

## Instalação

### 1. Instalar o Python

Recomendação: use Python `3.12` 64-bit.

O TensorFlow pode não instalar corretamente em versões muito novas do Python, como Python `3.14`. Se aparecer erro dizendo que não foi encontrada uma versão compatível do TensorFlow, provavelmente a versão do Python está incompatível.

### 2. Abrir o projeto no VS Code

Abra a pasta:

```text
C:\Users\Usuario\Downloads\python\projeto_mnist
```

No VS Code, abra o terminal integrado.

### 3. Criar o ambiente virtual

No Prompt de Comando do Windows, use:

```cmd
py -3.12 -m venv .venv
```

Se o comando acima não funcionar, tente:

```cmd
python -m venv .venv
```

### 4. Ativar o ambiente virtual

No Prompt de Comando, use:

```cmd
.venv\Scripts\activate.bat
```

No PowerShell, use:

```powershell
.\.venv\Scripts\Activate.ps1
```

Quando o ambiente virtual estiver ativado, o terminal deve mostrar algo parecido com:

```text
(.venv) C:\Users\Usuario\Downloads\python\projeto_mnist>
```

### 5. Instalar as dependências

Com o ambiente virtual ativado, execute:

```cmd
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Como Treinar o Modelo

Execute:

```cmd
python treinar_modelo.py
```

Durante o treinamento, o programa irá mostrar:

- O resumo da arquitetura da rede neural.
- O andamento das épocas de treinamento.
- A perda e a acurácia nos dados de teste.
- O caminho onde o modelo foi salvo.

Ao final, será criado o arquivo:

```text
modelo_mnist.keras
```

## Como Fazer a Previsão de Uma Imagem

Para testar uma imagem da pasta `imagens`, execute:

```cmd
python prever_imagem.py numero_2.png
```

Exemplo de saída:

```text
Imagem analisada: C:\Users\Usuario\Downloads\python\projeto_mnist\imagens\numero_2.png
Numero previsto: 2
Confianca: 99.68%
```

Também é possível informar o caminho relativo:

```cmd
python prever_imagem.py imagens\numero_5.png
```

Ou o caminho completo:

```cmd
python prever_imagem.py C:\Users\Usuario\Downloads\python\projeto_mnist\imagens\numero_7.png
```

## Como Testar Todas as Imagens de Uma Vez

O script `prever_imagem.py` também possui a opção `--todos`.

Ela testa todas as imagens da pasta `imagens`.

Execute:

```cmd
python prever_imagem.py --todos
```

Exemplo de saída:

```text
Testando 23 imagem(ns) da pasta: C:\Users\Usuario\Downloads\python\projeto_mnist\imagens

exemplo.png               -> numero 2 | confianca 99.94%
numero_0.png              -> numero 0 | confianca 99.96%
numero_1.png              -> numero 1 | confianca 99.95%
numero_2.png              -> numero 2 | confianca 100.00%
numero_3.png              -> numero 3 | confianca 99.92%
```

## Como Adicionar Suas Próprias Imagens

Coloque a imagem dentro da pasta `imagens`.

Exemplo:

```text
imagens/meu_numero.png
```

Depois execute:

```cmd
python prever_imagem.py meu_numero.png
```

Para obter melhores resultados, use imagens com:

- Apenas um número por imagem.
- Número centralizado.
- Boa diferença entre fundo e número.
- Pouco ruído visual.
- Fundo escuro com número claro, quando possível.

O script também tenta lidar com imagens de fundo claro e número escuro. Nesse caso, ele inverte automaticamente as cores antes da previsão.

## Como Funciona o Pré-processamento

Antes de enviar uma imagem para o modelo, o script `prever_imagem.py` precisa deixá-la parecida com as imagens do MNIST.

As etapas são:

1. Abrir a imagem com Pillow.
2. Converter para escala de cinza.
3. Redimensionar para `28x28`.
4. Verificar a média de brilho das bordas.
5. Inverter as cores se o fundo parecer claro.
6. Normalizar os pixels dividindo por `255`.
7. Ajustar o formato para `1x28x28x1`.

Esse formato final significa:

- `1`: quantidade de imagens sendo previstas.
- `28`: altura da imagem.
- `28`: largura da imagem.
- `1`: canal de cor em escala de cinza.

## Arquitetura da Rede Neural

A rede neural criada no arquivo `treinar_modelo.py` é uma CNN simples.

Ela possui:

- Camada de entrada com formato `28x28x1`.
- Primeira camada convolucional com `32` filtros.
- Camada de pooling.
- Segunda camada convolucional com `64` filtros.
- Outra camada de pooling.
- Camada `Flatten`.
- Camada densa com `64` neurônios.
- Camada `Dropout`.
- Camada final com `10` neurônios e ativação `softmax`.

A saída possui `10` neurônios porque existem `10` classes possíveis:

```text
0, 1, 2, 3, 4, 5, 6, 7, 8, 9
```

## Função de Ativação e Perda

Na saída do modelo é usada a função `softmax`.

Ela transforma os resultados em probabilidades. Assim, o modelo informa qual classe parece mais provável.

A função de perda usada é:

```text
sparse_categorical_crossentropy
```

Essa função é adequada para classificação com várias classes quando os rótulos são números inteiros, como no MNIST.

## Observações Sobre a Confiança

A confiança indica a probabilidade atribuída pelo modelo à classe escolhida.

Exemplo:

```text
Numero previsto: 5
Confianca: 99.98%
```

Isso significa que, segundo o modelo, a classe mais provável é `5`, com probabilidade de `99.98%`.

Uma confiança alta não garante que a previsão esteja correta. Ela apenas mostra que o modelo está bastante seguro da própria resposta.

## Problemas Comuns

### Erro: `No matching distribution found for tensorflow`

Esse erro geralmente acontece quando a versão do Python não é compatível com o TensorFlow.

Solução recomendada:

1. Instale Python `3.12` 64-bit.
2. Apague o ambiente virtual antigo.
3. Crie novamente o ambiente virtual.
4. Instale as dependências outra vez.

No Prompt de Comando:

```cmd
rmdir /s /q .venv
py -3.12 -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

### Erro: `ModuleNotFoundError: No module named 'tensorflow'`

Esse erro indica que o TensorFlow não foi instalado no ambiente Python atual.

Verifique se o ambiente virtual está ativado e rode:

```cmd
python -m pip install -r requirements.txt
```

### Erro: `ModuleNotFoundError: No module named 'PIL'`

Esse erro indica que a biblioteca Pillow não foi instalada.

Rode:

```cmd
python -m pip install pillow
```

Ou instale todas as dependências:

```cmd
python -m pip install -r requirements.txt
```

### Erro: `Modelo nao encontrado`

Esse erro aparece quando o arquivo `modelo_mnist.keras` ainda não existe.

Execute primeiro:

```cmd
python treinar_modelo.py
```

Depois rode a previsão:

```cmd
python prever_imagem.py numero_2.png
```

### O modelo errou uma imagem própria

Isso pode acontecer porque o modelo foi treinado com imagens do MNIST, que têm um estilo específico de escrita manual.

Para melhorar o resultado:

- Centralize melhor o número.
- Use uma imagem com bom contraste.
- Evite imagens coloridas ou com fundo complexo.
- Use apenas um dígito por imagem.
- Tente desenhar o número em estilo parecido com escrita manual.

## Comandos Principais

Criar ambiente virtual:

```cmd
py -3.12 -m venv .venv
```

Ativar ambiente virtual:

```cmd
.venv\Scripts\activate.bat
```

Instalar dependências:

```cmd
python -m pip install -r requirements.txt
```

Treinar modelo:

```cmd
python treinar_modelo.py
```

Prever uma imagem:

```cmd
python prever_imagem.py numero_2.png
```

Testar todas as imagens:

```cmd
python prever_imagem.py --todos
```

## Sugestões Para Evolução do Projeto

Algumas melhorias possíveis:

- Criar uma interface gráfica simples.
- Permitir desenhar o número com o mouse.
- Salvar os resultados das previsões em um arquivo CSV.
- Mostrar a imagem processada antes da previsão.
- Comparar diferentes arquiteturas de rede neural.
- Aumentar o número de épocas de treinamento.
- Criar uma matriz de confusão para avaliar os erros do modelo.

## Uso Acadêmico

Este projeto pode ser usado para demonstrar conceitos básicos de Inteligência Artificial, aprendizado supervisionado, redes neurais convolucionais e classificação de imagens.

Ele é adequado para atividades introdutórias porque utiliza um dataset conhecido, possui uma arquitetura simples e mostra todas as etapas principais de um fluxo de machine learning.

