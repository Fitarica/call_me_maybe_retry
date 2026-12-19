from dataclasses import dataclass

from src.grammars.json_grammar import JSONGrammar
from src.grammars.parameter_grammar import Guard, ParameterGrammar
from src.models.input import ParameterType


@dataclass
class KeyValueParamStateMachine:
    """Represent the finite state machine for a function's JSON parameters.

    Store the initial state, transition table, validation guards, and
    parameter types required to generate a valid parameter object.
    """
    initial: str
    transitions: dict[str, dict[str, str]]
    guards: dict[str, Guard]
    parameter_types: dict[str, ParameterType]

    @staticmethod
    def _generate_param_keys_states(
        key: str,
        transitions: dict[str, dict[str, str]],
    ) -> None:
        """Generate character-level transitions for a JSON parameter key.

        Add states for the opening quote, individual key characters,
        and closing quote followed by the key/value separator.

        Args:
            key: Parameter name to encode into the grammar.
            transitions: Transition table to populate with the generated key states.
        """

        opening = f"KEY_PARAM_{key}_OPENING_QUOTE"
        prefix = f"KEY_PARAM_{key}"
        done = f"KEY_PARAM_{key}_DONE"
        separator = f"DELIM_COLON_{key}"
        # Opening quote starts the parameter key.
        transitions[opening] = {'"': f"{prefix}_0"}
        # Generate the key one character at a time.
        transitions.update(
            JSONGrammar.generate_json_key_transitions(
                prefix, key, done
            )
        )
        # Closing quote leads to the key/value separator.
        transitions[done] = {'"': separator}

    @staticmethod
    def _generate_param_value_states(
        key: str,
        param_type: ParameterType,
        transitions: dict[str, dict[str, str]],
        guards: dict[str, Guard],
        next_value: str,
        separator: str,
    ) -> None:
        """Generate the value grammar corresponding to a parameter's type.

        Delegate value-state generation to the appropriate parameter grammar
        for strings, numbers, or booleans.

        Args:
            key: Name of the parameter whose value grammar is generated.
            param_type: Declared parameter type determining the value grammar.
            transitions: Transition table to populate with generated states.
            guards: Guard mapping to populate with generated validation guards.
            next_value: State to enter after the parameter value is completed.
            separator: JSON delimiter following the parameter value.

        Raises:
            ValueError: If the parameter type is unsupported.
        """

        if param_type is ParameterType.string:
            ParameterGrammar.generate_str_value_states(
                key, transitions, guards, next_value, separator
            )
        elif param_type is ParameterType.number:
            ParameterGrammar.generate_num_value_states(
                key, transitions, next_value, separator
            )
        elif param_type is ParameterType.integer:
            ParameterGrammar.generate_int_value_states(
                key, transitions, next_value, separator
            )
        elif param_type is ParameterType.boolean:
            ParameterGrammar.generate_bool_value_states(
                key, transitions, next_value, separator
            )
        else:
            raise ValueError(f"Unsupported parameter type: {param_type}")

    @staticmethod
    def generate_fn_params_state_transitions(
        params: dict[str, ParameterType],
    ) -> "KeyValueParamStateMachine":
        """Generate the complete FSM for a function's JSON parameter object.

        Preserve parameter declaration order and generate the corresponding
        key and value grammars. Configure separators between parameters and
        the closing object state. Handle empty parameter definitions separately.

        Args:
            params: Mapping of parameter names to their declared types.

        Returns:
            KeyValueParamStateMachine: Generated FSM containing the initial state,
                transitions, guards, and parameter type definitions.
        """""

        transitions: dict[str, dict[str, str]] = {}
        guards: dict[str, Guard] = {}
        # Preserve the parameter declaration order.
        param_keys = list(params)
        # An empty parameter object closes immediately.
        if not param_keys:
            return KeyValueParamStateMachine(
                initial="OBJ_ROOT_CLOSING_BRACE",
                transitions=transitions,
                guards=guards,
                parameter_types={},
            )
        for index, key in enumerate(param_keys):
            # Determine if this is the last parameter.
            is_last = index == len(param_keys) - 1
            # Select the next parameter or the closing object state.
            next_value = (
                "OBJ_ROOT_CLOSING_BRACE"
                if is_last
                else f"KEY_PARAM_{param_keys[index + 1]}_OPENING_QUOTE"
            )
            # Use a comma between parameters and a brace after the last one.
            separator = "}" if is_last else ","
            # Generate this parameter's key grammar.
            KeyValueParamStateMachine._generate_param_keys_states(key, transitions)
            # Generate this parameter's value grammar.
            KeyValueParamStateMachine._generate_param_value_states(
                key=key,
                param_type=params[key],
                transitions=transitions,
                guards=guards,
                next_value=next_value,
                separator=separator,
            )
        return KeyValueParamStateMachine(
            initial=f"KEY_PARAM_{param_keys[0]}_OPENING_QUOTE",
            transitions=transitions,
            guards=guards,
            parameter_types=dict(params),
        )
