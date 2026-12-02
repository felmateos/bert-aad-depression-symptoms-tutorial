<a name="readme-top"></a>

[![Contributors][contributors-shield]][contributors-url]
[![Forks][forks-shield]][forks-url]
[![Stargazers][stars-shield]][stars-url]
[![Issues][issues-shield]][issues-url]
[![MIT License][license-shield]][license-url]
[![LinkedIn][linkedin-shield]][linkedin-url]

<br />
<div align="center">
    <a href="https://github.com/felmateos/income-analysis">
        <img src="images/data_exchange.png" alt="Logo" width="80" height="80">
    </a>
  <h3 align="center">BERT-AAD: Adaptação de Domínio Não Supervisionada para Sintomas de Depressão</h3>

  <p align="center">
    Tutorial e implementação do AAD (ADDA + destilação de conhecimento) no BERT, com reprodução do artigo original e um estudo de caso do inglês do Reddit para o português do Twitter
    <br />
    <br />
    <a href="docs/index.html">Apresentação</a>
    ·
    <a href="https://github.com/felmateos/bert-aad-depression-symptoms-tutorial/issues">Report Bug</a>
    ·
    <a href="https://github.com/felmateos/bert-aad-depression-symptoms-tutorial/issues">Request Feature</a>
  </p>
</div>

---

## 📌 Contexto Geral

Este repositório acompanha um tutorial, escrito para a disciplina SIN5016 (Aprendizado de Máquina) da EACH-USP, sobre o **AAD** (*Adversarial Adaptation with Distillation*), proposto por Ryu, Lee e Lee (2022). O AAD adapta um BERT ajustado num domínio de origem rotulado a um domínio-alvo **sem rótulos**. Ele combina dois princípios:

- **Alinhar:** como no ADDA (Tzeng et al., 2017), um codificador do alvo aprende a enganar um discriminador que separa representações da origem e do alvo.
- **Não esquecer:** uma destilação de conhecimento (Hinton, Vinyals e Dean, 2015) obriga esse codificador a reproduzir, nos textos da origem, as saídas do modelo original. Sem essa âncora, o treino adversarial distorce as representações do BERT até a classificação ficar aleatória.

A implementação é aplicada a dois cenários:

1. **Reprodução:** três pares de domínios de resenhas de produtos do artigo original, para verificar se a implementação está correta.
2. **Estudo de caso:** um detector de sintomas de depressão treinado no **BDI-Sen** (sentenças do Reddit em inglês, julgadas por especialistas) e levado ao **SetembroBR** (publicações do Twitter em português), sem nenhum rótulo de sintoma no alvo.

A apresentação interativa do método, com o efeito da temperatura na destilação e um diagrama dos três passos, está em [`docs/`](docs/) ([HTML](docs/index.html) · [PDF](docs/apresentacao-bert-aad.pdf)).

---

## 🗃️ Hierarquia do Projeto

```bash
bert-aad-depression-symptoms-tutorial/
├── config/                     # parâmetros de cada etapa
│   ├── experimento.yaml        # sintomas, seleções do alvo, sementes, avaliação
│   ├── traducao.yaml           # TranslateGemma
│   ├── encoders.yaml           # codificadores candidatos e treino na origem
│   ├── aad.yaml                # adaptação (C2) e busca da C2-aj
│   └── sanity.yaml             # reprodução nas resenhas
│
├── data/                       # gerado pelos scripts (fora do git)
│   ├── corpora/                # corpora brutos, obtidos à parte (ver abaixo)
│   ├── 00_origem/              # BDI-Sen filtrado para os 6 sintomas
│   ├── 01_traducao/            # BDI-Sen em português
│   ├── 02_alvo/                # 80 publicações por usuário do SetembroBR, por seleção
│   ├── 03_treino_origem/       # C1: modelo da origem, por codificador e semente
│   ├── 04_adaptacao/           # C2: modelos adaptados pelo AAD
│   ├── 05_anotacao/            # probabilidades por publicação e sintoma
│   ├── 06_avaliacao/           # classificador de diagnóstico e testes
│   ├── 90_sanity/              # reprodução nas resenhas
│   └── 99_relato/              # tabelas finais
│
├── docs/                       # apresentação do método (HTML interativo e PDF)
├── estado/                     # escolhas gravadas pelos scripts durante a execução
├── resultados/selecoes/        # escolhas usadas no artigo (ver "Execução")
├── manual/                     # análise de erros feita à mão
│
├── notebooks/
│   ├── 00_origem.ipynb                 # gera a etapa 00_origem
│   ├── 00_eda_bdisen_treino.ipynb      # análise exploratória da origem
│   ├── 01_target_eda.ipynb             # análise exploratória do alvo
│   ├── 02_bert_aad_experiment.ipynb    # passo a passo da C1 e da C2
│   └── apresentacao_aad.ipynb          # simulação 2D usada na apresentação
│
├── src/
│   ├── estudo.py               # localização de configs, dados e estado
│   ├── dados.py                # leitura e preparação do BDI-Sen e do SetembroBR
│   ├── traducao.py             # etapa 01: tradução
│   ├── alvo.py                 # etapa 02: seleção das publicações do alvo
│   ├── modelo.py               # classificador multirrótulo sobre o [CLS]
│   ├── treino_origem.py        # etapa 03: C1
│   ├── aad.py                  # etapas 04 e 90: AAD e reprodução
│   ├── anotacao.py             # etapa 05: anotação dos usuários
│   ├── avaliacao.py            # etapa 06: avaliação e regras de decisão
│   ├── estatistica.py          # bootstrap e testes
│   └── simulacao_aad.py        # simulação 2D da apresentação
│
├── estudo.yaml                 # hipóteses, condições e etapas
├── LICENSE
├── README.md
└── requirements.txt
```

---

## ⚡ Conjuntos de Dados

Nenhum dado é distribuído neste repositório. O BDI-Sen e o SetembroBR contêm dados de saúde mental e são usados sob os termos de seus autores.

| Corpus | Papel | Conteúdo | Acesso |
|---|---|---|---|
| **BDI-Sen** (Pérez et al., 2023) | origem | sentenças do Reddit, em inglês, com relevância para os sintomas do BDI-II julgada por especialistas | solicitar aos autores |
| **SetembroBR** (Santos et al., 2023) | alvo | publicações do Twitter, em português, de usuários com diagnóstico de depressão autorrelatado e de controles | solicitar aos autores |
| **Resenhas** (Ryu, Lee e Lee, 2022) | reprodução | resenhas de produtos da Amazon e de companhias aéreas | [bzantium/bert-AAD](https://github.com/bzantium/bert-AAD) |

O estudo de caso usa uma versão do SetembroBR que traz, para cada publicação, uma nota de relevância para depressão (de 0 a 10). A nota serve só para selecionar publicações.

Os corpora ficam em `data/corpora/`:

```bash
data/corpora/
├── BDI-Sen/splits/{train,val,test}-with-control.jsonl
├── SetembroBR/{train,test}_D{,_c}_SetembroBR_v6.csv
├── SetembroBR - Relevancia/{train_D_relevancia_1to10_all,teste_D_relevancia_1to10}.pkl
└── bert-AAD/<domínio>/          # books, dvd, kitchen, airline...
```

---

## ⚙️ Projeto do Experimento

### Condições

- **C1 (sem adaptação):** BERTimbau ajustado no BDI-Sen traduzido e aplicado direto ao alvo.
- **C2 (AAD):** o codificador da C1 adaptado ao SetembroBR, com a configuração do artigo original.
- **Variantes da C2:** C2-rel, com os textos do alvo estratificados pela nota de relevância, e C2-aj, com o recorte dos pesos do discriminador, a taxa de aprendizado e o número de épocas escolhidos por uma busca sem rótulos do alvo.

### Pipeline

1. **Origem:** os seis sintomas do BDI-Sen com ao menos 35 positivos no treino (tristeza, perda de prazer, pessimismo, sentimento de fracasso, autodepreciação e irritabilidade).
2. **Tradução:** inglês → português do Brasil com o TranslateGemma de 12 bilhões de parâmetros, executado localmente.
3. **Alvo:** 80 publicações por usuário, por três critérios (maior relevância, mais recentes e aleatórias).
4. **C1:** três codificadores candidatos (BERTimbau, NorBERTo e mmBERT), três sementes. O BERTimbau teve a maior AUC média na validação.
5. **C2:** AAD com destilação multirrótulo (uma sigmoide por sintoma), temperatura 20.
6. **Avaliação:** sem rótulos de sintoma no alvo, a qualidade das anotações é medida pelo diagnóstico dos usuários. As probabilidades por sintoma viram 24 atributos por usuário, uma regressão logística prevê o diagnóstico, e a métrica é a AUC no teste.

A hipótese principal (H1), registrada antes da anotação do teste, era que a AUC com o AAD superaria a AUC sem adaptação em ao menos 0,01, com significância estatística, nas três sementes.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## 📊 Resultados

### Reprodução nas resenhas

Acurácia (%) no domínio-alvo, média de três sementes.

| Par | Sem adaptação (obtido / artigo) | AAD (obtido / artigo) | Ganho (obtido / artigo) |
|---|---|---|---|
| cozinha → companhias aéreas | 81,6 / 80,4 | 86,1 / 85,9 | +4,5 / +5,5 |
| DVDs → livros | 86,6 / 85,0 | 87,1 / 87,0 | +0,4 / +2,0 |
| livros → DVDs (controle) | 86,0 / 86,6 | 86,5 / 86,5 | +0,5 / −0,1 |

A implementação reproduz o ponto final do artigo a até 0,2 ponto percentual nos três pares.

### Estudo de caso no SetembroBR

AUC do classificador de diagnóstico no teste (2.696 usuários, 337 com diagnóstico), média de três sementes.

| Publicações por usuário | Sem adaptação | AAD | Diferença | Sementes com ganho |
|---|---|---|---|---|
| 80 de maior relevância | 0,651 | 0,642 | −0,009 | 1 de 3 |
| 80 mais recentes | 0,638 | 0,619 | −0,019 | 0 de 3 |
| 80 aleatórias | 0,627 | 0,602 | −0,025 | 0 de 3 |

---

## 🔎 Análise dos Resultados

O AAD **não melhorou** o detector no estudo de caso, e a H1 não foi confirmada. As duas variantes também ficaram abaixo da C1. O sinal de treino explica o resultado: com a configuração do artigo, a acurácia do discriminador chegou a 0,85 na terceira época; com o discriminador enfraquecido pela busca, ela ficou perto de 0,5 em duas sementes. O codificador do alvo recebeu um sinal ora forte demais, ora nulo, sem o equilíbrio observado nas resenhas.

### Limitações

1. **Tradução automática:** a origem é traduzida e o alvo é português nativo. O desenho não isola o quanto a tradução contribuiu para o resultado.
2. **Medida indireta:** sem rótulos de sintoma no alvo, as anotações foram avaliadas pelo diagnóstico dos usuários, não por julgamento de sintoma.
3. **Codificador multilíngue sem tradução:** treinar um codificador multilíngue na origem em inglês e deixar o AAD cobrir idioma e plataforma ao mesmo tempo é uma alternativa que não foi testada.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## 🚀 Como Reproduzir

### Git Clone

```bash
git clone https://github.com/felmateos/bert-aad-depression-symptoms-tutorial.git
cd bert-aad-depression-symptoms-tutorial
```

### Instalação das bibliotecas

Python 3.11 e GPU com CUDA 12.4 (o `torch` e o `vllm` estão fixados para essa versão).

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

O TranslateGemma exige aceitar a licença do Gemma no Hugging Face. Crie um `.env` na raiz com o token:

```bash
HF_TOKEN=<seu token>
```

Os pesos baixados ficam em `models/`, fora do git.

### Acesso aos dados

Obtenha os corpora listados em **Conjuntos de Dados** e coloque-os em `data/corpora/`, na estrutura indicada lá.

### Execução

Todos os comandos partem da raiz do repositório.

```bash
# 00 · origem: execute notebooks/00_origem.ipynb no Jupyter
# 01 · tradução
python src/traducao.py --split all

# 02 · alvo
python src/alvo.py

# 03 · C1: treino na origem e seleção do codificador
python src/treino_origem.py treinar --encoder all --semente all
python src/treino_origem.py selecionar

# 90 · reprodução nas resenhas
python src/aad.py sanity

# 04 · C2: AAD a partir da C1 de cada semente
python src/aad.py c2

# 05 e 06 · anotação e avaliação
python src/anotacao.py --condicao c1 --split test
python src/anotacao.py --condicao c2 --split test
python src/avaliacao.py --split test
```

Cada script tem outras opções (variantes, ablação sem destilação, busca da C2-aj); veja `python src/<script>.py --help`.

**Escolhas usadas no artigo.** As etapas 03 e 04 gravam em `estado/` as escolhas feitas na validação (codificador, tratamento dos rótulos ausentes, variante da C1 e configuração da C2-aj), que as etapas seguintes leem. As escolhas usadas no artigo estão em `resultados/selecoes/`. Para reproduzir sem refazer as seleções, copie-as para `estado/`:

```bash
cp resultados/selecoes/*.yaml estado/
```

O campo `commit` desses arquivos se refere ao repositório onde o experimento foi conduzido, não a este.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

---

## 🛡️ Ética

Os corpora foram usados sem redistribuição e sem envio a serviços externos; a tradução rodou localmente. Nenhuma publicação do SetembroBR é reproduzida neste repositório. Os modelos aqui descritos são instrumentos de pesquisa, não ferramentas de diagnóstico.

## 📚 Referências

- RYU, M.; LEE, G.; LEE, K. Knowledge distillation for BERT unsupervised domain adaptation. *Knowledge and Information Systems*, v. 64, n. 11, p. 3113–3128, 2022. DOI: [10.1007/s10115-022-01736-y](https://doi.org/10.1007/s10115-022-01736-y).
- TZENG, E.; HOFFMAN, J.; SAENKO, K.; DARRELL, T. Adversarial discriminative domain adaptation. In: *IEEE Conference on Computer Vision and Pattern Recognition (CVPR)*, 2017. DOI: [10.1109/CVPR.2017.316](https://doi.org/10.1109/CVPR.2017.316).
- HINTON, G.; VINYALS, O.; DEAN, J. Distilling the knowledge in a neural network. *arXiv*, 2015. [arXiv:1503.02531](https://arxiv.org/abs/1503.02531).
- PÉREZ, A. et al. BDI-Sen: A sentence dataset for clinical symptoms of depression. In: *SIGIR*, 2023.
- SANTOS, W. R. dos et al. SetembroBR: a social media corpus for depression and anxiety disorder prediction. *Language Resources and Evaluation*, 2023. DOI: [10.1007/s10579-022-09633-0](https://doi.org/10.1007/s10579-022-09633-0).
- SOUZA, F.; NOGUEIRA, R.; LOTUFO, R. BERTimbau: pretrained BERT models for Brazilian Portuguese. In: *BRACIS*, 2020.

## 🤝 Contribuição

Contribuições são bem-vindas!
Sinta-se à vontade para propor melhorias, relatar problemas ou abrir pull requests.

## 📜 Licença

Este projeto é licenciado sob a Licença MIT.

<p align="right">(<a href="#readme-top">back to top</a>)</p>

[contributors-shield]: https://img.shields.io/github/contributors/felmateos/bert-aad-depression-symptoms-tutorial.svg?style=for-the-badge
[contributors-url]: https://github.com/felmateos/bert-aad-depression-symptoms-tutorial/graphs/contributors
[forks-shield]: https://img.shields.io/github/forks/felmateos/bert-aad-depression-symptoms-tutorial.svg?style=for-the-badge
[forks-url]: https://github.com/felmateos/bert-aad-depression-symptoms-tutorial/network/members
[stars-shield]: https://img.shields.io/github/stars/felmateos/bert-aad-depression-symptoms-tutorial.svg?style=for-the-badge
[stars-url]: https://github.com/felmateos/bert-aad-depression-symptoms-tutorial/stargazers
[issues-shield]: https://img.shields.io/github/issues/felmateos/bert-aad-depression-symptoms-tutorial.svg?style=for-the-badge
[issues-url]: https://github.com/felmateos/bert-aad-depression-symptoms-tutorial/issues
[license-shield]: https://img.shields.io/github/license/felmateos/bert-aad-depression-symptoms-tutorial.svg?style=for-the-badge
[license-url]: https://github.com/felmateos/bert-aad-depression-symptoms-tutorial/blob/main/LICENSE
[linkedin-shield]: https://img.shields.io/badge/-LinkedIn-black.svg?style=for-the-badge&logo=linkedin&colorB=555
[linkedin-url]: https://linkedin.com/in/felmateos
