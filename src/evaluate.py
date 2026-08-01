"""
Script COMPLETO para avaliar prompts otimizados.

Este script:
1. Carrega dataset de avaliação de arquivo .jsonl (datasets/bug_to_user_story.jsonl)
2. Cria/atualiza dataset no LangSmith
3. Puxa prompts otimizados do LangSmith Hub (fonte única de verdade)
4. Executa os prompts contra o dataset via LangSmith Evaluation API (evaluate)
5. Calcula 5 métricas (Helpfulness, Correctness, F1-Score, Clarity, Precision)
6. Publica cada score como feedback de um EXPERIMENTO no LangSmith
   (visível em Datasets & Testing > <dataset> > Experiments)
7. Exibe resumo no terminal com o link do experimento

Suporta múltiplos providers de LLM:
- OpenAI (gpt-4o, gpt-4o-mini)
- Google Gemini (gemini-2.5-flash)

Configure o provider no arquivo .env através da variável LLM_PROVIDER.
"""

import os
import sys
import json
from typing import List, Dict, Any, Optional
from pathlib import Path
from dotenv import load_dotenv
from langsmith import Client, evaluate
from langchain import hub
from langchain_core.prompts import ChatPromptTemplate
from utils import check_env_vars, format_score, print_section_header, get_llm as get_configured_llm
from metrics import evaluate_f1_score, evaluate_clarity, evaluate_precision

load_dotenv()

# Métricas publicadas no LangSmith (ordem usada no resumo do terminal)
METRIC_KEYS = ["helpfulness", "correctness", "f1_score", "clarity", "precision"]

# Score mínimo exigido pela atividade
THRESHOLD = 0.8


def get_llm():
    return get_configured_llm(temperature=0)


def load_dataset_from_jsonl(jsonl_path: str) -> List[Dict[str, Any]]:
    examples = []

    try:
        with open(jsonl_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:  # Ignorar linhas vazias
                    example = json.loads(line)
                    examples.append(example)

        return examples

    except FileNotFoundError:
        print(f"❌ Arquivo não encontrado: {jsonl_path}")
        print("\nCertifique-se de que o arquivo datasets/bug_to_user_story.jsonl existe.")
        return []
    except json.JSONDecodeError as e:
        print(f"❌ Erro ao parsear JSONL: {e}")
        return []
    except Exception as e:
        print(f"❌ Erro ao carregar dataset: {e}")
        return []


def create_evaluation_dataset(client: Client, dataset_name: str, jsonl_path: str) -> str:
    print(f"Criando dataset de avaliação: {dataset_name}...")

    examples = load_dataset_from_jsonl(jsonl_path)

    if not examples:
        print("❌ Nenhum exemplo carregado do arquivo .jsonl")
        return dataset_name

    print(f"   ✓ Carregados {len(examples)} exemplos do arquivo {jsonl_path}")

    try:
        datasets = client.list_datasets(dataset_name=dataset_name)
        existing_dataset = None

        for ds in datasets:
            if ds.name == dataset_name:
                existing_dataset = ds
                break

        if existing_dataset:
            print(f"   ✓ Dataset '{dataset_name}' já existe, usando existente")
            return dataset_name
        else:
            dataset = client.create_dataset(dataset_name=dataset_name)

            for example in examples:
                client.create_example(
                    dataset_id=dataset.id,
                    inputs=example["inputs"],
                    outputs=example["outputs"]
                )

            print(f"   ✓ Dataset criado com {len(examples)} exemplos")
            return dataset_name

    except Exception as e:
        print(f"   ⚠️  Erro ao criar dataset: {e}")
        return dataset_name


def pull_prompt_from_langsmith(prompt_name: str) -> ChatPromptTemplate:
    try:
        print(f"   Puxando prompt do LangSmith Hub: {prompt_name}")
        prompt = hub.pull(prompt_name)
        print(f"   ✓ Prompt carregado com sucesso")
        return prompt

    except Exception as e:
        error_msg = str(e).lower()

        print(f"\n{'=' * 70}")
        print(f"❌ ERRO: Não foi possível carregar o prompt '{prompt_name}'")
        print(f"{'=' * 70}\n")

        if "not found" in error_msg or "404" in error_msg:
            print("⚠️  O prompt não foi encontrado no LangSmith Hub.\n")
            print("AÇÕES NECESSÁRIAS:")
            print("1. Verifique se você já fez push do prompt otimizado:")
            print(f"   python src/push_prompts.py")
            print()
            print("2. Confirme se o prompt foi publicado com sucesso em:")
            print(f"   https://smith.langchain.com/prompts")
            print()
            print(f"3. Certifique-se de que o nome do prompt está correto: '{prompt_name}'")
            print()
            print("4. Se você alterou o prompt no YAML, refaça o push:")
            print(f"   python src/push_prompts.py")
        else:
            print(f"Erro técnico: {e}\n")
            print("Verifique:")
            print("- LANGSMITH_API_KEY está configurada corretamente no .env")
            print("- Você tem acesso ao workspace do LangSmith")
            print("- Sua conexão com a internet está funcionando")

        print(f"\n{'=' * 70}\n")
        raise


def extract_question(inputs: Dict[str, Any]) -> str:
    """Extrai o texto de entrada do exemplo, independente do nome do campo."""
    if not isinstance(inputs, dict):
        return "N/A"

    return inputs.get("question", inputs.get("bug_report", inputs.get("pr_title", "N/A")))


def build_target(prompt_template: ChatPromptTemplate, llm: Any):
    """
    Cria a função-alvo executada pelo LangSmith para cada exemplo do dataset.

    O retorno desta função é gravado como `outputs` da run dentro do experimento.
    """
    chain = prompt_template | llm

    def bug_to_user_story(inputs: Dict[str, Any]) -> Dict[str, Any]:
        response = chain.invoke(inputs)
        return {"answer": response.content}

    return bug_to_user_story


def custom_metrics_evaluator(
    inputs: Dict[str, Any],
    outputs: Dict[str, Any],
    reference_outputs: Dict[str, Any]
) -> Dict[str, Any]:
    """
    Evaluator LLM-as-Judge registrado no LangSmith.

    Executa as 3 métricas base de metrics.py e deriva Helpfulness/Correctness,
    devolvendo os 5 scores como feedbacks separados do experimento. O campo
    `comment` carrega o reasoning do avaliador, visível na UI do LangSmith.
    """
    question = extract_question(inputs)
    answer = outputs.get("answer", "") if isinstance(outputs, dict) else ""
    reference = reference_outputs.get("reference", "") if isinstance(reference_outputs, dict) else ""

    if not answer:
        return {
            "results": [
                {"key": key, "score": 0.0, "comment": "Resposta vazia — o prompt não gerou output"}
                for key in METRIC_KEYS
            ]
        }

    f1 = evaluate_f1_score(question, answer, reference)
    clarity = evaluate_clarity(question, answer, reference)
    precision = evaluate_precision(question, answer, reference)

    helpfulness = (clarity["score"] + precision["score"]) / 2
    correctness = (f1["score"] + precision["score"]) / 2

    return {
        "results": [
            {
                "key": "helpfulness",
                "score": round(helpfulness, 4),
                "comment": "Métrica derivada: média de Clarity e Precision",
            },
            {
                "key": "correctness",
                "score": round(correctness, 4),
                "comment": "Métrica derivada: média de F1-Score e Precision",
            },
            {
                "key": "f1_score",
                "score": f1["score"],
                "comment": f"Precision: {f1['precision']} | Recall: {f1['recall']} | {f1['reasoning']}",
            },
            {
                "key": "clarity",
                "score": clarity["score"],
                "comment": clarity["reasoning"],
            },
            {
                "key": "precision",
                "score": precision["score"],
                "comment": precision["reasoning"],
            },
        ]
    }


def aggregate_scores(results: Any) -> Dict[str, float]:
    """Calcula a média de cada métrica a partir dos feedbacks do experimento."""
    collected: Dict[str, List[float]] = {key: [] for key in METRIC_KEYS}

    for row in results:
        evaluation_results = row.get("evaluation_results") or {}

        for feedback in evaluation_results.get("results", []):
            if feedback.key in collected and feedback.score is not None:
                collected[feedback.key].append(float(feedback.score))

    return {
        key: round(sum(scores) / len(scores), 4) if scores else 0.0
        for key, scores in collected.items()
    }


def get_experiment_url(client: Client, experiment_name: str) -> Optional[str]:
    """Retorna o link direto do experimento no LangSmith."""
    try:
        return client.read_project(project_name=experiment_name).url
    except Exception:
        return None


def evaluate_prompt(
    prompt_name: str,
    dataset_name: str,
    client: Client
) -> Dict[str, Any]:
    print(f"\n🔍 Avaliando: {prompt_name}")

    try:
        prompt_template = pull_prompt_from_langsmith(prompt_name)
        llm = get_llm()

        provider = os.getenv("LLM_PROVIDER", "openai")
        llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
        eval_model = os.getenv("EVAL_MODEL", "gpt-4o")
        max_concurrency = int(os.getenv("MAX_CONCURRENCY", "4"))

        print("   Executando experimento no LangSmith...")

        results = evaluate(
            build_target(prompt_template, llm),
            data=dataset_name,
            evaluators=[custom_metrics_evaluator],
            experiment_prefix=prompt_name.split("/")[-1],
            description=(
                f"Avaliação LLM-as-Judge do prompt '{prompt_name}' "
                f"({provider}/{llm_model}, juiz: {eval_model})"
            ),
            metadata={
                "prompt": prompt_name,
                "llm_provider": provider,
                "llm_model": llm_model,
                "eval_model": eval_model,
                "threshold": THRESHOLD,
            },
            max_concurrency=max_concurrency,
            client=client,
        )

        return {
            "scores": aggregate_scores(results),
            "experiment_name": results.experiment_name,
            "experiment_url": get_experiment_url(client, results.experiment_name),
        }

    except Exception as e:
        print(f"   ❌ Erro na avaliação: {e}")
        return {
            "scores": {key: 0.0 for key in METRIC_KEYS},
            "experiment_name": None,
            "experiment_url": None,
        }


def display_results(prompt_name: str, result: Dict[str, Any]) -> bool:
    scores = result["scores"]

    print("\n" + "=" * 50)
    print(f"Prompt: {prompt_name}")
    print("=" * 50)

    print("\nMétricas Derivadas:")
    print(f"  - Helpfulness: {format_score(scores['helpfulness'], threshold=THRESHOLD)}")
    print(f"  - Correctness: {format_score(scores['correctness'], threshold=THRESHOLD)}")

    print("\nMétricas Base:")
    print(f"  - F1-Score: {format_score(scores['f1_score'], threshold=THRESHOLD)}")
    print(f"  - Clarity: {format_score(scores['clarity'], threshold=THRESHOLD)}")
    print(f"  - Precision: {format_score(scores['precision'], threshold=THRESHOLD)}")

    average_score = sum(scores.values()) / len(scores)

    print("\n" + "-" * 50)
    print(f"📊 MÉDIA GERAL: {average_score:.4f}")
    print("-" * 50)

    if result.get("experiment_name"):
        print(f"\n🧪 Experimento LangSmith: {result['experiment_name']}")
    if result.get("experiment_url"):
        print(f"🔗 {result['experiment_url']}")

    all_above_threshold = all(score >= THRESHOLD for score in scores.values())
    passed = all_above_threshold and average_score >= THRESHOLD

    if passed:
        print(f"\n✅ STATUS: APROVADO - Todas as métricas >= {THRESHOLD}")
    else:
        print(f"\n❌ STATUS: REPROVADO")
        failed_metrics = [name for name, score in scores.items() if score < THRESHOLD]
        if failed_metrics:
            print(f"⚠️  Métricas abaixo de {THRESHOLD}: {', '.join(failed_metrics)}")
        print(f"⚠️  Média atual: {average_score:.4f} | Necessário: {THRESHOLD:.4f}")

    return passed


def main():
    print_section_header("AVALIAÇÃO DE PROMPTS OTIMIZADOS")

    provider = os.getenv("LLM_PROVIDER", "openai")
    llm_model = os.getenv("LLM_MODEL", "gpt-4o-mini")
    eval_model = os.getenv("EVAL_MODEL", "gpt-4o")

    print(f"Provider: {provider}")
    print(f"Modelo Principal: {llm_model}")
    print(f"Modelo de Avaliação: {eval_model}\n")

    required_vars = ["LANGSMITH_API_KEY", "LLM_PROVIDER"]
    if provider == "openai":
        required_vars.append("OPENAI_API_KEY")
    elif provider in ["google", "gemini"]:
        required_vars.append("GOOGLE_API_KEY")

    if not check_env_vars(required_vars):
        return 1

    client = Client()
    project_name = os.getenv("LANGSMITH_PROJECT", "prompt-optimization-challenge-resolved")

    jsonl_path = "datasets/bug_to_user_story.jsonl"

    if not Path(jsonl_path).exists():
        print(f"❌ Arquivo de dataset não encontrado: {jsonl_path}")
        print("\nCertifique-se de que o arquivo existe antes de continuar.")
        return 1

    dataset_name = f"{project_name}-eval"
    create_evaluation_dataset(client, dataset_name, jsonl_path)

    print("\n" + "=" * 70)
    print("PROMPTS PARA AVALIAR")
    print("=" * 70)
    print("\nEste script irá puxar prompts do LangSmith Hub.")
    print("Certifique-se de ter feito push dos prompts antes de avaliar:")
    print("  python src/push_prompts.py\n")

    username = os.getenv("USERNAME_LANGSMITH_HUB", "")
    if not username:
        print("❌ USERNAME_LANGSMITH_HUB não configurada no .env")
        print("   Configure seu username do LangSmith Hub antes de continuar.")
        return 1

    prompts_to_evaluate = [
        f"{username}/bug_to_user_story_v2",
    ]

    all_passed = True
    evaluated_count = 0
    results_summary = []

    for prompt_name in prompts_to_evaluate:
        evaluated_count += 1

        try:
            result = evaluate_prompt(prompt_name, dataset_name, client)

            passed = display_results(prompt_name, result)
            all_passed = all_passed and passed

            results_summary.append({
                "prompt": prompt_name,
                "scores": result["scores"],
                "experiment_url": result.get("experiment_url"),
                "passed": passed
            })

        except Exception as e:
            print(f"\n❌ Falha ao avaliar '{prompt_name}': {e}")
            all_passed = False

            results_summary.append({
                "prompt": prompt_name,
                "scores": {key: 0.0 for key in METRIC_KEYS},
                "experiment_url": None,
                "passed": False
            })

    print("\n" + "=" * 50)
    print("RESUMO FINAL")
    print("=" * 50 + "\n")

    if evaluated_count == 0:
        print("⚠️  Nenhum prompt foi avaliado")
        return 1

    print(f"Prompts avaliados: {evaluated_count}")
    print(f"Aprovados: {sum(1 for r in results_summary if r['passed'])}")
    print(f"Reprovados: {sum(1 for r in results_summary if not r['passed'])}\n")

    print("Experimentos publicados no LangSmith:")
    for summary in results_summary:
        url = summary["experiment_url"] or "(não publicado — verifique os erros acima)"
        print(f"  - {summary['prompt']}: {url}")
    print()

    if all_passed:
        print(f"✅ Todos os prompts atingiram todas as métricas >= {THRESHOLD}!")
        print(f"\n✓ Confira o dataset e os experimentos em:")
        print(f"  https://smith.langchain.com/datasets")
        print("\nPróximos passos:")
        print("1. Documente o processo no README.md")
        print("2. Capture screenshots das avaliações")
        print("3. Faça commit e push para o GitHub")
        return 0
    else:
        print(f"⚠️  Alguns prompts não atingiram todas as métricas >= {THRESHOLD}")
        print("\nPróximos passos:")
        print("1. Refatore os prompts com score baixo")
        print("2. Faça push novamente: python src/push_prompts.py")
        print("3. Execute: python src/evaluate.py novamente")
        return 1

if __name__ == "__main__":
    sys.exit(main())
