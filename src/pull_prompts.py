"""
Script para fazer pull de prompts do LangSmith Prompt Hub.

Este script:
1. Conecta ao LangSmith usando credenciais do .env
2. Faz pull dos prompts do Hub
3. Salva localmente em prompts/bug_to_user_story_v1.yml

SIMPLIFICADO: Usa serialização nativa do LangChain para extrair prompts.
"""

import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from langchain import hub
from utils import save_yaml, check_env_vars, print_section_header

load_dotenv()

PROMPT_NAME = "leonanluppi/bug_to_user_story_v1"
OUTPUT_PATH = Path(__file__).parent.parent / "prompts" / "bug_to_user_story_v1.yml"


def pull_prompts_from_langsmith():
    """Faz pull do prompt do LangSmith Hub e salva localmente em YAML."""
    print(f"Fazendo pull do prompt: {PROMPT_NAME}")
    prompt = hub.pull(PROMPT_NAME)

    # Extrai os textos do prompt (system/user) para salvar em YAML
    system_prompt = ""
    user_prompt = ""

    if hasattr(prompt, "messages"):
        for message in prompt.messages:
            template = message.prompt.template
            if message.__class__.__name__.startswith("System"):
                system_prompt = template
            else:
                user_prompt = template
    else:
        system_prompt = getattr(prompt, "template", "")

    data = {
        "bug_to_user_story_v1": {
            "description": "Prompt inicial de baixa qualidade (baixado do LangSmith Hub)",
            "system_prompt": system_prompt,
            "user_prompt": user_prompt or "{bug_report}",
            "version": "v1",
        }
    }

    save_yaml(data, str(OUTPUT_PATH))
    print(f"✓ Prompt salvo em: {OUTPUT_PATH}")
    return True


def main():
    """Função principal"""
    print_section_header("PULL DO PROMPT INICIAL (v1)")

    if not check_env_vars(["LANGSMITH_API_KEY"]):
        return 1

    try:
        pull_prompts_from_langsmith()
        return 0
    except Exception as e:
        print(f"❌ Erro ao fazer pull do prompt: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
