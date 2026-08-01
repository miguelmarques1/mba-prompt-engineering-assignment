"""
Script para fazer push de prompts otimizados ao LangSmith Prompt Hub.

Este script:
1. Lê os prompts otimizados de prompts/bug_to_user_story_v2.yml
2. Valida os prompts
3. Faz push PÚBLICO para o LangSmith Hub
4. Adiciona metadados (tags, descrição, técnicas utilizadas)

SIMPLIFICADO: Código mais limpo e direto ao ponto.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langsmith import Client
from langchain_core.prompts import ChatPromptTemplate
from utils import load_yaml, check_env_vars, print_section_header

load_dotenv()

PROMPT_NAME = "bug_to_user_story_v2"
PROMPT_PATH = Path(__file__).parent.parent / "prompts" / "bug_to_user_story_v2.yml"


def push_prompt_to_langsmith(prompt_name: str, prompt_data: dict) -> bool:
    """
    Faz push do prompt otimizado para o LangSmith Hub (PÚBLICO).

    Args:
        prompt_name: Nome do prompt
        prompt_data: Dados do prompt

    Returns:
        True se sucesso, False caso contrário
    """
    system_prompt = prompt_data["system_prompt"]
    user_prompt = prompt_data.get("user_prompt", "{bug_report}")

    prompt_template = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", user_prompt),
    ])

    tags = prompt_data.get("tags", []) + prompt_data.get("techniques_applied", [])

    client = Client()
    url = client.push_prompt(
        prompt_name,
        object=prompt_template,
        tags=tags,
        description=prompt_data.get("description", ""),
        is_public=True,
    )
    print(f"✓ Prompt publicado: {url}")
    return True


def validate_prompt(prompt_data: dict) -> tuple[bool, list]:
    """
    Valida estrutura básica de um prompt (versão simplificada).

    Args:
        prompt_data: Dados do prompt

    Returns:
        (is_valid, errors) - Tupla com status e lista de erros
    """
    errors = []

    if not prompt_data:
        return (False, ["Arquivo YAML vazio ou inválido"])

    for field in ["description", "system_prompt", "user_prompt"]:
        if not prompt_data.get(field):
            errors.append(f"Campo obrigatório ausente ou vazio: {field}")

    techniques = prompt_data.get("techniques_applied", [])
    if len(techniques) < 2:
        errors.append(f"Mínimo de 2 técnicas requeridas, encontradas: {len(techniques)}")

    return (len(errors) == 0, errors)


def main():
    """Função principal"""
    print_section_header("PUSH DO PROMPT OTIMIZADO (v2)")

    if not check_env_vars(["LANGSMITH_API_KEY"]):
        return 1

    raw_data = load_yaml(str(PROMPT_PATH))
    prompt_data = raw_data.get(PROMPT_NAME, raw_data) if raw_data else raw_data

    is_valid, errors = validate_prompt(prompt_data)
    if not is_valid:
        print("❌ Prompt inválido:")
        for error in errors:
            print(f"   - {error}")
        return 1

    try:
        push_prompt_to_langsmith(PROMPT_NAME, prompt_data)

        username = os.getenv("USERNAME_LANGSMITH_HUB", "")
        if username:
            print(f"\nPróximo passo: python src/evaluate.py")
            print(f"Prompt no Hub: {username}/{PROMPT_NAME}")
        return 0
    except Exception as e:
        print(f"❌ Erro ao fazer push do prompt: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
