from src.grammars.function_name_grammar import FnNameGrammar
from src.grammars.json_grammar import JSONGrammar
from src.models.input import FunctionCatalog


JSON_TRANSITIONS: dict[str, dict[str, str]] = {
    # Open the root JSON object.
    "OBJ_ROOT_START": {
        "{": "OBJ_ROOT_AFTER_OPEN",
    },

    # Begin the required "name" key.
    "OBJ_ROOT_AFTER_OPEN": {
        '"': "KEY_NAME_0",
    },

    # Close the "name" key and process its separator.
    "KEY_NAME_DONE": {
        '"': "DELIM_COLON_NAME",
    },
    "DELIM_COLON_NAME": {
        ":": "VAL_NAME_STR_OPENING_QUOTE",
    },

    # Open the function-name string.
    "VAL_NAME_STR_OPENING_QUOTE": {
        '"': "TRIE_FN_",
    },

    # After the function name, expect the parameters key.
    "VAL_NAME_STR_DONE": {
        ",": "OBJ_ROOT_AFTER_COMMA",
    },
    "OBJ_ROOT_AFTER_COMMA": {
        '"': "KEY_PARAMETERS_0",
    },

    # Close the "parameters" key and process its separator.
    "KEY_PARAMETERS_DONE": {
        '"': "DELIM_COLON_PARAMETERS",
    },
    "DELIM_COLON_PARAMETERS": {
        ":": "OBJ_PARAMS_OPENING_BRACE",
    },

    # Open the parameters object.
    "OBJ_PARAMS_OPENING_BRACE": {
        "{": "OBJ_PARAMS_START",
    },

    # Runtime dispatches to the selected function FSM here.
    "OBJ_PARAMS_START": {},

    # Close the root object.
    "OBJ_ROOT_CLOSING_BRACE": {
        "}": "ACCEPT",
    },

    "ACCEPT": {},
}


def _check_target_exists(
    transitions: dict[str, dict[str, str]],
) -> None:
    """Validate that every transition references an existing state.

    Iterate through the transition table and verify that every target
    state is declared as a key in the same table.

    Args:
        transitions: Mapping of states to their character transitions
            and corresponding target states.

    Raises:
        ValueError: If a transition references an undeclared target state.
    """

    for state, edges in transitions.items():
        for char, target in edges.items():
            if target not in transitions:
                raise ValueError(
                    f"State {state} - {char!r} "
                    f"is missing target {target}"
                )


def build_transitions(
    catalog: FunctionCatalog,
) -> dict[str, dict[str, str]]:
    """Build the global JSON grammar from the available function catalog.

    Copy the base JSON transitions, generate character-level transitions
    for the fixed JSON keys and available function names, and validate
    the resulting transition table.

    Args:
        catalog: Catalog containing the available function definitions.

    Returns:
        dict[str, dict[str, str]]: Complete global transition table mapping
            states and input characters to their target states.

    Raises:
        ValueError: If a generated transition references an undeclared state.
    """

    # Copy the global transitions to avoid modifying the constant.
    merged = {
        state: dict(edges)
        for state, edges in JSON_TRANSITIONS.items()
    }

    # Generate the fixed "name" key character by character.
    merged.update(
        JSONGrammar.generate_json_key_transitions(
            prefix="KEY_NAME",
            text="name",
            done="KEY_NAME_DONE",
        )
    )

    # Generate the fixed "parameters" key character by character.
    merged.update(
        JSONGrammar.generate_json_key_transitions(
            prefix="KEY_PARAMETERS",
            text="parameters",
            done="KEY_PARAMETERS_DONE",
        )
    )

    # Generate the character-level trie for available function names.
    fn_name_grammar = FnNameGrammar()
    merged.update(
        fn_name_grammar.generate_function_name_transitions(
            [function.name for function in catalog.root]
        )
    )

    # Validate the completed global transition table.
    _check_target_exists(merged)

    return merged
