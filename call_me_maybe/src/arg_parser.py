"""
https://realpython.com/ref/stdlib/argparse/
https://www.youtube.com/watch?v=88pl8TuuKz0
"""

import argparse
from pathlib import Path


FUNCTIONS_DEFINITION_PATH = Path("data/input/functions_definition.json")
INPUT_FILE_PATH = Path("data/input/function_calling_tests.json")
OUTPUT_FILE_PATH = Path("data/output/function_calls.json")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the function-calling pipeline.

    Configure and parse arguments specifying the paths to the function
    definitions, input prompts, and output JSON file.

    Args:
        argv: Optional list of command-line arguments to parse. If None,
            arguments are read from sys.argv.

    Returns:
        argparse.Namespace: An object containing the parsed arguments:
            - functions_definition: Path to the function definitions JSON.
            - input: Path to the input prompts JSON.
            - output: Path to the output JSON file.
    """
    parser = argparse.ArgumentParser(
        prog="python -m src",
        description="Translate natural language prompts into structured function calls.",
    )
    parser.add_argument(
        "--functions_definition",
        type=Path,
        default=FUNCTIONS_DEFINITION_PATH,
        help="Path to JSON file describing the available functions",
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=INPUT_FILE_PATH,
        help="Path where the function calls are written",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=OUTPUT_FILE_PATH,
        help="Path where the JSON results are written",
    )
    return parser.parse_args(argv)
