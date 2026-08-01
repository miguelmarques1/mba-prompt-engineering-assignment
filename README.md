# Pull, Otimização e Avaliação de Prompts com LangChain e LangSmith

Conversão de relatos de bug em User Stories, com prompt versionado no LangSmith Prompt Hub e avaliado por métricas customizadas LLM-as-Judge.

**Resultado final: todas as 5 métricas ≥ 0.8 — média geral 0.9685 ✅**

| Helpfulness | Correctness | F1-Score | Clarity | Precision | Média |
|:---:|:---:|:---:|:---:|:---:|:---:|
| 0.99 ✓ | 0.95 ✓ | 0.91 ✓ | 0.99 ✓ | 0.99 ✓ | **0.9685** |

- **Prompt público no Hub:** [`miguelemarques/bug_to_user_story_v2`](https://smith.langchain.com/hub/miguelemarques/bug_to_user_story_v2)
- **Provider:** Google Gemini (`gemini-3.6-flash` para geração e para avaliação)
- **Dataset:** `MBA-eval` — 15 bugs (5 simples, 7 médios, 3 complexos)

---

## Sumário

- [Anotações do processo](#anotações-do-processo)
- [A) Técnicas Aplicadas (Fase 2)](#a-técnicas-aplicadas-fase-2)
- [B) Resultados Finais](#b-resultados-finais)
- [C) Como Executar](#c-como-executar)
- [Testes de validação](#testes-de-validação)
- [Estrutura do projeto](#estrutura-do-projeto)

---

## Anotações do processo

> Estas são as anotações originais escritas durante a execução do desafio. Todo o restante deste README foi redigido com auxílio de IA **a partir destas anotações** e das evidências reais coletadas no LangSmith — nenhum número foi estimado ou inventado.

**1ª tentativa**

> Melhorei a técnica do Role Prompting para deixar mais precisa ao meu problema e dei dois exemplos, aplicando a técnica do Few-shot. Além disso, coloquei um trecho no prompt indicando para ele pensar passo a passo e seguindo uma estrutura de pensamento, usando o conceito de Chain of Thought (CoT). Optei por essas técnicas porque considerei que elas seriam suficientes para orientar o modelo tanto sobre o papel que deveria assumir, quanto sobre o formato esperado da resposta e o processo de raciocínio necessário para transformar relatos de bugs em User Stories consistentes.
>
> PROMPT: https://smith.langchain.com/prompts/bug_to_user_story_v2/b48459cf?organizationId=97b70bd8-e2c7-429d-9919-6494bf329b75&tab=0

**2ª tentativa**

> Vi que a única métrica que eu ainda estava abaixo da média era a de F1, aproveitei e pegar no LangSmith os casos em que a métrica de f1 foi abaixo da média e peguei o motivo disso para conseguir ajustar o PROMPT com maior precisão. Percebi inclusive que a métrica de F1 era sempre menor em BUGs mais detalhados, pois quanto mais detalhado o BUG, mas detalhado seria também o REFERENCE, por isso ajustei o prompt para ele analisar também a complexidade da descrição do BUG, se os dados passados seriam suficientes para adicionar os tópicos de Critérios de Acessibilidade, Contexto Técnico... Se fossem, passar a colocar isso no OUTPUT. Passei esses casos como campos opcionais para serem colocados no output também se houver informações suficientes para preenchê-los na descrição do BUG e dei um exemplo de um caso complexo onde tem vários problemas e uma descrição bem aprofundada. E, por fim, dito que eu vi que tem vários campos opcionais que podem vir a entrar, optei por utilizar o Skeleton of Thought ao invés do Chain of Thought para fazer com que ele primeiro estipule quais tópicos vão estar na saída a depender da profundidade da descrição do BUG e, aí, entrar em tópico por tópico para documentá-lo com abrangência.
>
> PROMPT: https://smith.langchain.com/prompts/bug_to_user_story_v2/eb57a6b9?organizationId=97b70bd8-e2c7-429d-9919-6494bf329b75&tab=0

**Conclusão**

> Consegui uma boa métrica com essas edições na 2ª tentativa, acho que muito por ter pego o motivo pela qual a IA pontuou aquilo e quais exemplos estavam com notas baixas para aquelas X métricas.

---

## A) Técnicas Aplicadas (Fase 2)

O prompt otimizado está em [`prompts/bug_to_user_story_v2.yml`](prompts/bug_to_user_story_v2.yml) e declara três técnicas no campo `techniques_applied`.

### 1. Role Prompting

**Por que:** o prompt v1 abria com "Você é um assistente que ajuda a transformar relatos de bugs" — genérico demais para ancorar o vocabulário e o nível de detalhe esperado de documentação ágil. A persona foi especializada no problema real: não basta "assistente", é preciso alguém que documente a **dor do usuário** com exatidão.

**Como foi aplicado:**

```yaml
# Persona
Você é um Product Manager Sênior, especialista em transformar relatos técnicos de BUGs em
User Stories, focado em garantir a DOR do usuário seja documentada com exatidão e
objetividade em uma User Story.
```

### 2. Few-shot Learning *(obrigatório)*

**Por que:** descrever o formato em texto não é suficiente para fixar estrutura de saída. Exemplos concretos de entrada/saída ancoram o modelo no template exato — `Como <persona>, eu quero <objetivo>, para que <benefício>` seguido de critérios em Given-When-Then.

**Como foi aplicado:** três exemplos de complexidade crescente, propositalmente escalonados:

| Exemplo | Complexidade | O que demonstra |
|---|---|---|
| 1 — busca com acentos | Simples | Template mínimo: user story + critérios de aceitação |
| 2 — edição de perfil | Médio | Template + seção *Contexto do Bug* |
| 3 — sincronização ERP/Portal | Complexo | Estrutura completa: critérios agrupados (A/B/C/D), Critérios Técnicos, Contexto do Problema e Tasks Técnicas Sugeridas |

O terceiro exemplo foi adicionado na 2ª iteração justamente para ensinar ao modelo **o que é uma saída completa** quando o bug é detalhado — a causa raiz do F1 baixo (ver seção B).

### 3. Skeleton of Thought (SoT)

**Por que:** esta foi a troca deliberada da 2ª iteração. A 1ª versão usava **Chain of Thought** ("Pense PASSO A PASSO..."), que ordenava o raciocínio mas não decidia *quais seções* deveriam existir na resposta. Como o formato passou a ter várias seções opcionais (Contexto Técnico, Critérios de Prevenção, Acessibilidade, Tasks…), o problema deixou de ser "raciocinar em ordem" e virou "escolher o esqueleto certo para a profundidade daquele bug". SoT resolve exatamente isso: primeiro define o esboço de tópicos, depois desenvolve cada um.

**Como foi aplicado:**

```yaml
# Processo de Pensamento
Utilize a abordagem Skeleton of Thought (SoT):
1. Analise cuidadosamente o relato do BUG.
2. Defina primeiro um esboço (skeleton) contendo apenas os tópicos que serão
   necessários para representar corretamente a User Story.
3. Inclua apenas os tópicos que fizerem sentido com base nas informações
   presentes no relato do BUG.
4. Após definir o esboço, desenvolva cada tópico individualmente, mantendo
   consistência entre eles e evitando informações inventadas.
5. Ao finalizar todos os tópicos, apresente apenas a resposta final, sem exibir
   o esboço nem o processo de raciocínio utilizado.
```

O passo 5 é importante: sem ele, o esqueleto vazaria para a saída e derrubaria Clarity e Precision.

### Tratamento de edge cases

O formato declara **seis seções opcionais** — Contexto do Bug, Contexto Técnico, Critérios Técnicos, Critérios de Prevenção, Critérios de Acessibilidade e Exemplo/Fórmula/Regra de Negócio — todas condicionadas à mesma regra: *"utilize apenas quando houver informações suficientes no relato do BUG"*. Isso cobre os dois extremos do dataset: bug de uma linha não ganha seções infladas (protege Precision), bug com logs e stack trace ganha o detalhamento que o ground truth espera (protege Recall).

### System vs User Prompt

Separação explícita, corrigindo um defeito do v1 — que repetia `{bug_report}` no system **e** no user prompt:

| | Conteúdo |
|---|---|
| **System** | Persona, objetivo, formato de saída, processo de pensamento (SoT), exemplos few-shot e regras |
| **User** | Apenas a instrução de conversão + a variável `{bug_report}` |

---

## B) Resultados Finais

### Dashboard do LangSmith

| Recurso | Link |
|---|---|
| Prompt público no Hub | [miguelemarques/bug_to_user_story_v2](https://smith.langchain.com/hub/miguelemarques/bug_to_user_story_v2) |
| Prompt — commit da 1ª iteração (`b48459cf`) | [ver no LangSmith](https://smith.langchain.com/prompts/bug_to_user_story_v2/b48459cf?organizationId=97b70bd8-e2c7-429d-9919-6494bf329b75&tab=0) |
| Prompt — commit da 2ª iteração (`eb57a6b9`) | [ver no LangSmith](https://smith.langchain.com/prompts/bug_to_user_story_v2/eb57a6b9?organizationId=97b70bd8-e2c7-429d-9919-6494bf329b75&tab=0) |
| Dataset `MBA-eval` (15 exemplos) | [ver no LangSmith](https://smith.langchain.com/o/97b70bd8-e2c7-429d-9919-6494bf329b75/datasets/710dcb2e-15c2-425d-bd21-b3f8c710666a) |
| Experimento 1 — `bug_to_user_story_v2-e88368c2` | [ver no LangSmith](https://smith.langchain.com/o/97b70bd8-e2c7-429d-9919-6494bf329b75/projects/p/2cecc9ef-ebcd-4b90-b1c9-29d23f703709) |
| Experimento 2 — `bug_to_user_story_v2-1763c0b2` | [ver no LangSmith](https://smith.langchain.com/o/97b70bd8-e2c7-429d-9919-6494bf329b75/projects/p/de27285c-3e05-44ce-a2b0-2de0360ef8fd) |

> O link do **prompt no Hub** é público. Os links de **dataset e experimentos** pertencem ao workspace pessoal e exigem acesso à conta — por isso todas as evidências estão reproduzidas como screenshots abaixo.

### Evolução entre as iterações

Valores lidos da API do LangSmith (média das 15 execuções de cada experimento):

| Métrica | 1ª iteração (CoT) | 2ª iteração (SoT) | Δ |
|---|:---:|:---:|:---:|
| Helpfulness | 0.9810 ✓ | **0.9943** ✓ | +0.0133 |
| Correctness | 0.8841 ✓ | **0.9512** ✓ | +0.0671 |
| **F1-Score** | **0.7834** ✗ | **0.9083** ✓ | **+0.1249** |
| Clarity | 0.9773 ✓ | **0.9947** ✓ | +0.0174 |
| Precision | 0.9847 ✓ | **0.9940** ✓ | +0.0093 |
| **Média geral** | **0.9221** | **0.9685** | +0.0464 |
| **Status** | ❌ REPROVADO | ✅ **APROVADO** | |

### Comparativo v1 (prompt ruim) × v2 (otimizado)

O `bug_to_user_story_v1` é o prompt de baixa qualidade baixado do Hub. A comparação abaixo é **estrutural** — o v1 não foi submetido ao avaliador, portanto não há scores numéricos para ele; os números da tabela anterior são das duas iterações do v2.

| Aspecto | v1 (baixa qualidade) | v2 (otimizado) |
|---|---|---|
| Persona | "Você é um assistente" — genérico | Product Manager Sênior, focado na dor do usuário |
| Few-shot | Nenhum exemplo | 3 exemplos (simples, médio, complexo) |
| Formato de saída | Não especificado | Template + Given-When-Then + 6 seções opcionais |
| Processo de raciocínio | Ausente | Skeleton of Thought em 5 passos |
| Regras de comportamento | Ausentes | 3 regras explícitas (formato, sem raciocínio exposto, objetividade) |
| System vs User | `{bug_report}` **duplicado** nos dois | Separação correta de responsabilidades |
| Edge cases | Sem tratamento | Seções condicionadas à profundidade do relato |
| Técnicas declaradas | Nenhuma | 3 (`techniques_applied`) |

### A iteração que resolveu o F1

O diagnóstico não foi por tentativa e erro: o *reasoning* do avaliador no LangSmith apontou a causa exata. No exemplo 7 (checkout com múltiplas falhas), o F1 foi **0.5185**, com:

> **Precision: 1.0 | Recall: 0.35** — "A resposta gerada possui excelente precisão (1.0), pois todas as informações apresentadas são corretas, altamente relevantes e tratam os 4 problemas apontados. Porém, o recall é baixo (0.35), pois a resposta omitiu grande parte do Ground Truth: não incluiu os Critérios Técnicos (como Redis, SELECT FOR UPDATE, DOMPurify), o Contexto do Bug, a lista de Tasks Técnicas e detalhou os Critérios de Aceitação de forma muito resumida em comparação com os cenários BDD esperados."

Ou seja: **o problema nunca foi precisão, era cobertura.** O modelo acertava tudo o que dizia, mas dizia pouco em bugs detalhados. Daí as duas mudanças da 2ª iteração — as seções opcionais e o exemplo complexo — que levaram o F1 de 0.78 para 0.91.

Isso explica também o padrão observado nas anotações: quanto mais rico o relato do bug, mais rico o `reference` do dataset, e maior a penalidade por omissão.

### Evidências (screenshots)

#### 1ª iteração — Chain of Thought · REPROVADO (F1 0.78)

**Prompt publicado no Hub (commit `b48459cf`)**

![Prompt da 1ª iteração no LangSmith Hub](screenshots/01-iteracao-1-prompt-hub.png)

**Experimento no dataset, com as 5 métricas**

![Visão geral do experimento da 1ª iteração](screenshots/02-iteracao-1-experimento-geral.png)

**Notas por exemplo — 15 execuções, com inputs e reference outputs**

![Notas por exemplo da 1ª iteração](screenshots/03-iteracao-1-notas-por-exemplo.png)

**Tracing: tokens, latência e custo por execução**

![Tracing da 1ª iteração](screenshots/04-iteracao-1-tracing-tokens-latencia.png)

**Reasoning da pior nota (F1 0.5185 — recall 0.35)**

![Reasoning da pior nota da 1ª iteração](screenshots/05-iteracao-1-reasoning-pior-nota.png)

**Saída do terminal — `MÉDIA GERAL: 0.9221`, REPROVADO**

![Terminal da 1ª iteração](screenshots/06-iteracao-1-terminal.png)

#### 2ª iteração — Skeleton of Thought · APROVADO (F1 0.91)

**Prompt publicado no Hub (commit `eb57a6b9`)**

![Prompt da 2ª iteração no LangSmith Hub](screenshots/07-iteracao-2-prompt-hub.png)

**Os dois experimentos lado a lado no dataset**

![Visão geral dos experimentos](screenshots/08-iteracao-2-experimento-geral.png)

**Notas por exemplo — 15 execuções**

![Notas por exemplo da 2ª iteração](screenshots/09-iteracao-2-notas-por-exemplo.png)

**Tracing: tokens, latência e custo por execução**

![Tracing da 2ª iteração](screenshots/10-iteracao-2-tracing-tokens-latencia.png)

**Reasoning da menor nota da rodada**

![Reasoning da pior nota da 2ª iteração](screenshots/11-iteracao-2-reasoning-pior-nota.png)

**Saída do terminal — `MÉDIA GERAL: 0.9685`, APROVADO**

![Terminal da 2ª iteração](screenshots/12-iteracao-2-terminal.png)

---

## C) Como Executar

### Pré-requisitos

- Python 3.9+
- Conta no [LangSmith](https://smith.langchain.com) com API Key
- API Key de um provider: [Google AI Studio](https://aistudio.google.com/app/apikey) (free) ou [OpenAI](https://platform.openai.com/api-keys)

### 1. Ambiente virtual e dependências

```bash
python -m venv venv

# Linux/macOS
source venv/bin/activate
# Windows
venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Variáveis de ambiente

Copie o template e preencha:

```bash
cp .env.example .env
```

```env
# LangSmith
LANGSMITH_TRACING=true
LANGSMITH_ENDPOINT=https://api.smith.langchain.com
LANGSMITH_API_KEY=sua_chave_aqui
LANGSMITH_PROJECT=MBA

# Username do LangSmith Hub (abra um prompt publicado e clique no cadeado 🔒 para vê-lo)
USERNAME_LANGSMITH_HUB=seu_username

# Provider usado neste projeto
LLM_PROVIDER=google
GOOGLE_API_KEY=sua_chave_aqui
LLM_MODEL=gemini-3.6-flash
EVAL_MODEL=gemini-3.6-flash

# Alternativa OpenAI
#LLM_PROVIDER=openai
#OPENAI_API_KEY=sua_chave_aqui
#LLM_MODEL=gpt-4o-mini
#EVAL_MODEL=gpt-4o
```

> O `.env` está no `.gitignore` — nunca versione suas chaves.

### 3. Fases do projeto

```bash
# Fase 1 — pull do prompt de baixa qualidade do Hub
python src/pull_prompts.py
#  → salva em prompts/bug_to_user_story_v1.yml

# Fase 2 — otimização (edição manual)
#  → prompts/bug_to_user_story_v2.yml

# Fase 3 — push do prompt otimizado (público, com tags e descrição)
python src/push_prompts.py
#  → publica {USERNAME_LANGSMITH_HUB}/bug_to_user_story_v2

# Fase 4 — avaliação: cria o dataset, roda o experimento e publica no LangSmith
python src/evaluate.py

# Fase 5 — testes de validação estática do prompt
pytest tests/test_prompts.py -v
```

### Variável opcional

| Variável | Padrão | Efeito |
|---|:---:|---|
| `MAX_CONCURRENCY` | `4` | Execuções paralelas em `evaluate.py`. Reduza para `1` se bater no rate limit do Gemini free (15 req/min). |

### Como a avaliação chega ao LangSmith

O `src/evaluate.py` usa a API oficial `langsmith.evaluate()`:

1. Cria (ou reaproveita) o dataset `{LANGSMITH_PROJECT}-eval` a partir de `datasets/bug_to_user_story.jsonl`.
2. Faz `hub.pull()` do prompt otimizado — o Hub é a fonte única de verdade.
3. Executa a chain `prompt | llm` contra os 15 exemplos, cada execução virando uma *run* rastreada.
4. Roda o evaluator LLM-as-Judge e grava as **5 métricas como feedback de cada exemplo**, com o *reasoning* do juiz no campo `comment` — é ele que permite o diagnóstico mostrado na seção B.
5. Imprime o resumo no terminal **a partir dos mesmos feedbacks** enviados ao LangSmith, então terminal e dashboard nunca divergem.

---

## Testes de validação

```bash
pytest tests/test_prompts.py -v
```

```
tests/test_prompts.py::TestPrompts::test_prompt_has_system_prompt PASSED     [ 16%]
tests/test_prompts.py::TestPrompts::test_prompt_has_role_definition PASSED   [ 33%]
tests/test_prompts.py::TestPrompts::test_prompt_mentions_format PASSED       [ 50%]
tests/test_prompts.py::TestPrompts::test_prompt_has_few_shot_examples PASSED [ 66%]
tests/test_prompts.py::TestPrompts::test_prompt_no_todos PASSED              [ 83%]
tests/test_prompts.py::TestPrompts::test_minimum_techniques PASSED           [100%]

============================== 6 passed ==============================
```

| Teste | O que valida |
|---|---|
| `test_prompt_has_system_prompt` | Campo existe, é string e não está vazio |
| `test_prompt_has_role_definition` | Role Prompting: `# Persona`, "Você é um…", "Atue como…" |
| `test_prompt_mentions_format` | Seção de formato + template da User Story + Critérios de Aceitação |
| `test_prompt_has_few_shot_examples` | Few-shot: no mínimo 2 blocos `## Exemplo N` |
| `test_prompt_no_todos` | Nenhum `[TODO]` esquecido em `description`, `system_prompt` ou `user_prompt` |
| `test_minimum_techniques` | `techniques_applied` é lista com ≥ 2 técnicas não vazias |

---

## Estrutura do projeto

```
mba-ia-pull-evaluation-prompt/
├── .env.example                      # Template das variáveis de ambiente
├── requirements.txt                  # Dependências Python
├── README.md                         # Este arquivo
│
├── prompts/
│   ├── bug_to_user_story_v1.yml      # Prompt inicial (pull do Hub)
│   └── bug_to_user_story_v2.yml      # Prompt otimizado
│
├── datasets/
│   └── bug_to_user_story.jsonl       # 15 exemplos de bugs
│
├── src/
│   ├── pull_prompts.py               # Pull do LangSmith Hub
│   ├── push_prompts.py               # Push ao LangSmith Hub (público)
│   ├── evaluate.py                   # Avaliação via langsmith.evaluate()
│   ├── metrics.py                    # Métricas LLM-as-Judge
│   └── utils.py                      # Funções auxiliares
│
├── tests/
│   └── test_prompts.py               # 6 testes de validação estática
│
└── screenshots/                      # Evidências das avaliações
```

---

## Stack

| Camada | Tecnologia |
|---|---|
| Linguagem | Python 3.12 |
| Framework | LangChain 0.3 |
| Avaliação e tracing | LangSmith 0.2 |
| Versionamento de prompts | LangSmith Prompt Hub |
| Formato de prompts | YAML |
| Testes | pytest 8.3 |
| LLM | Google Gemini (`gemini-3.6-flash`) — suporte também a OpenAI |
