import json
import sys
import time

from pydantic import ValidationError

from src.arg_parser import parse_args
from src.automation import StateMachine
from src.decoder import decode_token
from src.function_state import FunctionStateMachine
from src.llm import LLM
from src.models.input import FunctionCatalog, load_catalog, load_prompts
from src.models.output import FunctionCall
from src.output_generator import build_output, generate_output
from src.transitions import build_transitions


def check_prompt_match_function(
    prompt: str,
    catalog: FunctionCatalog,
    llm: LLM,
) -> bool:
    """Determine whether an available function can fulfil a user request.

    Uses the language model's next-token logits to compare the likelihood
    of TRUE and FALSE as possible classification answers.

    Args:
        prompt: User request to classify.
        catalog: Catalog containing the available function definitions.
        llm: Language model used to evaluate the request.

    Returns:
        True if the TRUE token has a higher logit than the FALSE token;
        otherwise, False.

    Raises:
        ValueError: If either classification answer is not encoded as
            exactly one token.
    """
    functions = "\n".join(
        f"{fd.name}: {fd.description}"
        for fd in catalog.root
    )

    # Ask the model if any available function can fulfill the request.
    check_msg = (
        "Determine whether the request can be fulfilled by an available function.\n"
        "Answer only TRUE or FALSE.\n\n"
        f"Available functions:\n{functions}\n\n"
        f"User request: {prompt}\n"
        "Answer:"
    )

    # encode the classification context.
    input_ids = llm.encode(check_msg)

    # get the logits for the next token.
    logits = llm.next_logits(input_ids)

    # encode both possible answers.
    true_ids = llm.encode(" TRUE")
    false_ids = llm.encode(" FALSE")

    # ensure both answers consist of one token.
    if len(true_ids) != 1 or len(false_ids) != 1:
        raise ValueError("TRUE and FALSE must each tokenize to one token")

    # Return whether TRUE has the higher logit.
    return logits[true_ids[0]] > logits[false_ids[0]]


def main(argv: list[str] | None = None) -> int:
    """Run the function-calling pipeline.

    Parse command-line arguments, load prompts and function definitions,
    construct the state machines, decode function calls using the LLM,
    and generate the output file.

    Args:
        argv: Optional list of command-line arguments. If None, arguments
            are read from the command line.

    Returns:
        int: 0 if the pipeline completes successfully, or 1 if an input
            file cannot be found or contains invalid JSON.
    """
    t_total_start = time.time()  # TODO remove TIMING debug
    args = parse_args(argv)
    t = time.time()  # TODO remove TIMING debug
    try:
        prompts = load_prompts(args.input)
        catalog = load_catalog(args.functions_definition)
    except FileNotFoundError as e:
        print(f"File not found: {e.filename}")
        return 1
    except ValidationError as e:
        print(f"Invalid json format {repr(e.errors()[0]['type'])}")
        return 1
    if not prompts.root:
        print("Error: input prompts are required", file=sys.stderr)
        return 1
    if not catalog.root:
        print("Error: function definitions are required", file=sys.stderr)
        return 1
    try:
        wrapper_state = build_transitions(catalog)
        fn_states = FunctionStateMachine.generate_fn_states(catalog)
    except (ValueError, KeyError, TypeError) as e:
        print(f"Error: could not build state machines: {e}")
        return 1
    print(f"[FINISHED] build FSM wrapper and functions: {time.time()-t:.2f}s", flush=True)  # TIMING
    try:
        llm = LLM()
    except (RuntimeError, OSError, ValueError) as e:
        print(f"Error: could not initialise LLM: {e}")
        return 1
    calls: list[FunctionCall] = []
    for entry in prompts.root:
        try:
            is_fn_in_catalog = check_prompt_match_function(entry.prompt, catalog, llm)
        except (ValueError, OSError, RuntimeError) as e:
            print(
                f"Error: could not validate prompt: "
                f"{entry.prompt}: {e}",
                file=sys.stderr,
            )
        if not is_fn_in_catalog:
            print(
                f"Error: No available function matches prompt: "
                f"{entry.prompt}",
                file=sys.stderr,
            )
            continue
        try:
            state_machine = StateMachine("OBJ_ROOT_START", wrapper_state, fn_states)
            raw_json = decode_token(llm, catalog, state_machine, entry.prompt)
        except (json.JSONDecodeError, ValidationError, RuntimeError) as e:
            print(f"{e}")
            continue
        if state_machine.current != "ACCEPT":
            print(
                f"WARNING, prompt {entry.prompt} stopped at state: {state_machine.current}"
            )
            continue
        try:
            call = build_output(entry.prompt, raw_json)
        except (json.JSONDecodeError, ValidationError) as e:
            print(f"{e}")
            continue
        calls.append(call)
    try:
        generate_output(calls, args.output)
    except OSError as e:
        print(f"Error: Could not write output file: {e}", file=sys.stderr)
        return 1
    print(f"Wrote {len(calls)} function calls to {args.output}")  # TODO remove debug
    print(f"[TIMING] TOTAL: {time.time()-t_total_start:.1f}s", flush=True)  # TODO remove TIMING debug
    return 0


if __name__ == "__main__":
    main()
