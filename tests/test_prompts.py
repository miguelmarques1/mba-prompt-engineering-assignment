"""
Testes automatizados para validação de prompts.
"""
import pytest
import yaml
import re
import sys
from pathlib import Path

# Adicionar src ao path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from utils import validate_prompt_structure

# Prompt otimizado validado por estes testes
PROMPT_NAME = "bug_to_user_story_v2"
PROMPT_PATH = str(Path(__file__).parent.parent / "prompts" / f"{PROMPT_NAME}.yml")

def load_prompts(file_path: str):
    """Carrega prompts do arquivo YAML."""
    with open(file_path, 'r', encoding='utf-8') as f:
        return yaml.safe_load(f)

class TestPrompts:
    def test_prompt_has_system_prompt(self):
        """Verifica se o campo 'system_prompt' existe e não está vazio."""
        prompt_data = load_prompts(PROMPT_PATH)[PROMPT_NAME]

        assert "system_prompt" in prompt_data, \
            f"Prompt '{PROMPT_NAME}' não possui o campo obrigatório 'system_prompt'"

        system_prompt = prompt_data["system_prompt"]

        assert isinstance(system_prompt, str), \
            f"Prompt '{PROMPT_NAME}': system_prompt deve ser uma string, recebido {type(system_prompt).__name__}"
        assert system_prompt.strip(), \
            f"Prompt '{PROMPT_NAME}': system_prompt não pode estar vazio"

    def test_prompt_has_role_definition(self):
        """Verifica se o prompt define uma persona (ex: "Você é um Product Manager")."""
        system_prompt = load_prompts(PROMPT_PATH)[PROMPT_NAME].get("system_prompt", "")

        role_patterns = [
            r"#\s*Persona",
            r"Você\s+é\s+um[a]?\s+\w+",
            r"Atue\s+como\s+um[a]?\s+\w+",
            r"Assuma\s+o\s+papel\s+de",
        ]

        matched = [pattern for pattern in role_patterns if re.search(pattern, system_prompt, re.IGNORECASE)]

        if not matched:
            pytest.fail(
                f"Prompt '{PROMPT_NAME}' não define uma persona (técnica Role Prompting).\n"
                f"Esperado ao menos um dos padrões: {role_patterns}\n"
                f"Primeiros 300 caracteres do system_prompt:\n{system_prompt[:300]}..."
            )

    def test_prompt_mentions_format(self):
        """Verifica se o prompt exige formato Markdown ou User Story padrão."""
        system_prompt = load_prompts(PROMPT_PATH)[PROMPT_NAME].get("system_prompt", "")

        # Deve declarar uma seção de formato de saída
        format_section_patterns = [
            r"#\s*Formato\s+de\s+Sa[ií]da",
            r"Formato\s+esperado",
            r"Estrutura\s+da\s+resposta",
        ]

        has_format_section = any(
            re.search(pattern, system_prompt, re.IGNORECASE) for pattern in format_section_patterns
        )

        assert has_format_section, (
            f"Prompt '{PROMPT_NAME}' não declara uma seção de formato de saída.\n"
            f"Esperado ao menos um dos padrões: {format_section_patterns}"
        )

        # Deve especificar o template da User Story
        has_user_story_template = re.search(
            r"Como\s+.{0,40}?,?\s*eu\s+quero\s+.{0,40}?,?\s*para\s+que",
            system_prompt,
            re.IGNORECASE | re.DOTALL,
        )

        assert has_user_story_template, (
            f"Prompt '{PROMPT_NAME}' não especifica o template padrão de User Story "
            f"('Como <persona>, eu quero <objetivo>, para que <benefício>')"
        )

        # Deve exigir os critérios de aceitação
        assert re.search(r"Crit[ée]rios\s+de\s+Aceita[çc][ãa]o", system_prompt, re.IGNORECASE), (
            f"Prompt '{PROMPT_NAME}' não exige a seção 'Critérios de Aceitação' na saída"
        )

    def test_prompt_has_few_shot_examples(self):
        """Verifica se o prompt contém exemplos de entrada/saída (técnica Few-shot)."""
        system_prompt = load_prompts(PROMPT_PATH)[PROMPT_NAME].get("system_prompt", "")

        examples = re.findall(r"#+\s*Exemplo\s*\d*", system_prompt, re.IGNORECASE)

        if len(examples) < 2:
            pytest.fail(
                f"Prompt '{PROMPT_NAME}' possui {len(examples)} exemplo(s); "
                f"a técnica Few-shot exige no mínimo 2.\n"
                f"Exemplos encontrados: {examples}"
            )

    def test_prompt_no_todos(self):
        """Garante que você não esqueceu nenhum `[TODO]` no texto."""
        prompt_data = load_prompts(PROMPT_PATH)[PROMPT_NAME]

        # Marcadores pendentes: '[TODO]' ou a palavra 'TODO' isolada.
        # Case-sensitive e com \b para não casar com o português "todo(s)"/"toda(s)".
        todo_pattern = re.compile(r"\[\s*TODO[^\]]*\]|\bTODO\b")

        fields_with_todo = {}
        for field in ["description", "system_prompt", "user_prompt"]:
            found = todo_pattern.findall(str(prompt_data.get(field, "")))
            if found:
                fields_with_todo[field] = found

        if fields_with_todo:
            pytest.fail(
                f"Prompt '{PROMPT_NAME}' ainda contém marcadores pendentes: {fields_with_todo}"
            )

    def test_minimum_techniques(self):
        """Verifica (através dos metadados do yaml) se pelo menos 2 técnicas foram listadas."""
        prompt_data = load_prompts(PROMPT_PATH)[PROMPT_NAME]

        techniques = prompt_data.get("techniques_applied", [])

        assert isinstance(techniques, list), (
            f"Prompt '{PROMPT_NAME}': 'techniques_applied' deve ser uma lista, "
            f"recebido {type(techniques).__name__}"
        )
        assert len(techniques) >= 2, (
            f"Prompt '{PROMPT_NAME}': mínimo de 2 técnicas requeridas, "
            f"encontradas {len(techniques)}: {techniques}"
        )

        empty_techniques = [i for i, technique in enumerate(techniques) if not str(technique).strip()]
        assert not empty_techniques, (
            f"Prompt '{PROMPT_NAME}': técnicas vazias nas posições {empty_techniques}"
        )

        # Mesma regra aplicada pelo push_prompts.py, via utils
        _, errors = validate_prompt_structure(prompt_data)
        technique_errors = [error for error in errors if "técnicas" in error]

        assert not technique_errors, (
            f"validate_prompt_structure reprovou o prompt '{PROMPT_NAME}': {technique_errors}"
        )

if __name__ == "__main__":
    pytest.main([__file__, "-v", "--tb=short"])