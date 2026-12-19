from src.models.input import FunctionCatalog


def build_prompt(catalog: FunctionCatalog, question: str) -> str:
    """Construct an LLM prompt containing available functions and a user question.

    Format the function catalog into textual descriptions, including each
    function's name, parameter names, parameter types, and description.
    Append the user question and a JSON function-call output instruction.

    Args:
        catalog: Catalog containing available function definitions and parameters.
        question: Natural language question to be translated into a function call.

    Returns:
        str: Formatted prompt containing the function definitions,
            user question, and expected JSON output instruction.
    """
    result: list[str] = []
    params: str = ""
    for fd in catalog.root:
        params = ", ".join(
            f"Param key = {k}: param type = "
            f"{v.type.value}" for k, v in fd.parameters.items())
        line = f"{fd.name} ({params}): [task] {fd.description}"
        result.append(line)

    result.append(f"User question: {question}")
    result.append("")
    result.append("Function call (JSON):")
    return "\n".join(result)