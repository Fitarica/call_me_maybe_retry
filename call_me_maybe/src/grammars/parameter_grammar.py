from typing import Callable

from src.grammars.json_grammar import JSONGrammar


Guard = Callable[[str, str], str | None]


class ParameterGrammar:
    """Generate finite-state machine transitions for JSON parameter values.

    Provides grammar generation for string, number, integer, and boolean
    parameter types, including validation of JSON string content.
    """
    @staticmethod
    def generate_number_transitions(
        key: str,
        next_value: str,
        separator: str,
    ) -> dict[str, dict[str, str]]:
        """Generate character-level transitions for a JSON number.

        Args:
            key: Name of the parameter being represented.
            next_value: FSM state to enter after the number is completed.
            separator: Character that terminates the number, such as a comma
                or closing brace.

        Returns:
            A dictionary mapping FSM states to character-to-next-state
            transitions. Supports negative numbers, fractions, and exponents.
        """
        prefix = f"VAL_PARAM_{key}_NUM"
        # Generate digit transitions for integer, fraction and exponent parts.
        non_zero = {str(d): f"{prefix}_INT" for d in range(1, 10)}
        any_digit = {str(d): f"{prefix}_INT" for d in range(10)}
        fraction_digit = {str(d): f"{prefix}_FRAC" for d in range(10)}
        exponent_digit = {str(d): f"{prefix}_EXP" for d in range(10)}
        # Allow the parameter separator after a complete number.
        termination = {separator: next_value}
        return {
            f"{prefix}_START": {
                "-": f"{prefix}_NEG",
                "0": f"{prefix}_LEAD_ZERO",
                **non_zero,
            },
            f"{prefix}_NEG": {
                "0": f"{prefix}_LEAD_ZERO",
                **non_zero,
            },
            f"{prefix}_LEAD_ZERO": {
                ".": f"{prefix}_FRAC_DOT",
                "e": f"{prefix}_EXP_MARK",
                "E": f"{prefix}_EXP_MARK",
                **termination
            },
            f"{prefix}_INT": {
                ".": f"{prefix}_FRAC_DOT",
                "e": f"{prefix}_EXP_MARK",
                "E": f"{prefix}_EXP_MARK",
                **any_digit,
            },
            f"{prefix}_FRAC_DOT": fraction_digit,
            f"{prefix}_FRAC": {
                "e": f"{prefix}_EXP_MARK",
                "E": f"{prefix}_EXP_MARK",
                **fraction_digit,
                **termination,
            },
            f"{prefix}_EXP_MARK": {
                "+": f"{prefix}_EXP_SIGN",
                "-": f"{prefix}_EXP_SIGN",
                **exponent_digit,
            },
            f"{prefix}_EXP_SIGN": exponent_digit,
            f"{prefix}_EXP": {
                **exponent_digit,
                **termination,
            },
        }

    @staticmethod
    def generate_integer_transitions(
        key: str,
        next_value: str,
        separator: str,
    ) -> dict[str, dict[str, str]]:
        """Generate character-level transitions for a JSON integer.

        Args:
            key: Name of the parameter being represented.
            next_value: FSM state to enter after the integer is completed.
            separator: Character that terminates the integer, such as a comma
                or closing brace.

        Returns:
            A dictionary mapping FSM states to character-to-next-state
            transitions. Supports negative integers and disallows fractions,
            exponents, and leading zeros.
        """
        prefix = f"VAL_PARAM_{key}_INT"
        # Generate digit transitions for integer, fraction and exponent parts.
        non_zero = {str(d): f"{prefix}_INT" for d in range(1, 10)}
        any_digit = {str(d): f"{prefix}_INT" for d in range(10)}
        # Allow the parameter separator after a complete number.
        termination = {separator: next_value}
        return {
            f"{prefix}_START": {
                "-": f"{prefix}_NEG",
                "0": f"{prefix}_LEAD_ZERO",
                **non_zero,
            },
            f"{prefix}_NEG": {
                "0": f"{prefix}_LEAD_ZERO",
                **non_zero,
            },
            f"{prefix}_LEAD_ZERO": {
                **termination,
            },
            f"{prefix}_INT": {
                **any_digit,
                **termination,
            },
        }

    @staticmethod
    def generate_str_value_states(
        key: str,
        transitions: dict[str, dict[str, str]],
        guards: dict[str, Guard],
        next_value: str,
        separator: str,
    ) -> None:
        """Add FSM states and guards for a JSON string parameter.

        Args:
            key: Name of the parameter being represented.
            transitions: FSM transition table to update.
            guards: Guard table to update with string-validation logic.
            next_value: FSM state to enter after the string is completed.
            separator: Character that follows the completed string.
        """

        prefix = f"VAL_PARAM_{key}_STR"
        opening = f"{prefix}_OPENING_QUOTE"
        end = f"{prefix}_END"
        # The JSON colon leads to the opening value quote.
        transitions[f"DELIM_COLON_{key}"] = {":": opening}
        # The opening quote enters string content.
        transitions[opening] = {'"': prefix}
        # The guard handles string content and its closing quote.
        transitions[prefix] = {}
        transitions[end] = {separator: next_value}
        guard = ParameterGrammar.string_guard(key, end)
        # Register the normal and escaped string states.
        guards[prefix] = guard
        guards[f"{prefix}_ESCAPE"] = guard
        guards[f"{prefix}_UNICODE"] = guard
        # Register all four Unicode escape digit states.
        for position in range(1, 4):
            guards[f"{prefix}_UNICODE_{position}"] = guard

    @staticmethod
    def generate_num_value_states(
        key: str,
        transitions: dict[str, dict[str, str]],
        next_value: str,
        separator: str,
    ) -> None:
        """Add FSM transitions for a JSON number parameter.

        Args:
            key: Name of the parameter being represented.
            transitions: FSM transition table to update.
            next_value: FSM state to enter after the number is completed.
            separator: Character that terminates the number.
        """

        start = f"VAL_PARAM_{key}_NUM_START"
        # The JSON colon leads to the number grammar.
        transitions[f"DELIM_COLON_{key}"] = {":": start}
        # Add integer, fraction and exponent transitions.
        transitions.update(
            ParameterGrammar.generate_number_transitions(key, next_value, separator)
        )

    @staticmethod
    def generate_int_value_states(
        key: str,
        transitions: dict[str, dict[str, str]],
        next_value: str,
        separator: str,
    ) -> None:
        """Add FSM transitions for a JSON integer parameter.

        Args:
            key: Name of the parameter being represented.
            transitions: FSM transition table to update.
            next_value: FSM state to enter after the integer is completed.
            separator: Character that terminates the integer.
        """
        start = f"VAL_PARAM_{key}_INT_START"
        transitions[f"DELIM_COLON_{key}"] = {":": start}
        transitions.update(
            ParameterGrammar.generate_integer_transitions(key, next_value, separator)
        )

    @staticmethod
    def generate_bool_value_states(
        key: str,
        transitions: dict[str, dict[str, str]],
        next_value: str,
        separator: str,
    ) -> None:
        """Add FSM transitions for a JSON boolean parameter.

        Args:
            key: Name of the parameter being represented.
            transitions: FSM transition table to update.
            next_value: FSM state to enter after the boolean is completed.
            separator: Character that follows the completed boolean.
        """

        prefix = f"VAL_PARAM_{key}"
        start = f"{prefix}_BOOL_START"
        end = f"{prefix}_BOOL_END"
        # The JSON colon leads to the boolean grammar.
        transitions[f"DELIM_COLON_{key}"] = {":": start}
        # Select either the true or false literal.
        transitions[start] = {
            "t": f"{prefix}_TRUE_0",
            "f": f"{prefix}_FALSE_0",
        }
        # Generate the true literal character by character.
        transitions.update(
            JSONGrammar.generate_json_key_transitions(
                f"{prefix}_TRUE",
                "true",
                end,
            )
        )
        # Generate the false literal character by character.
        transitions.update(
            JSONGrammar.generate_json_key_transitions(
                f"{prefix}_FALSE",
                "false",
                end,
            )
        )
        # The completed boolean is followed by its separator.
        transitions[end] = {separator: next_value}

    @staticmethod
    def string_guard(key: str, done: str) -> Guard:
        """Create a guard that validates JSON string characters and escapes.

        Args:
            key: Name of the string parameter being validated.
            done: FSM state to enter when the closing quote is encountered.

        Returns:
            A guard function that receives the current FSM state and
            character, returning the next state or None if the character
            is invalid.
        """

        state = f"VAL_PARAM_{key}_STR"
        escape_state = f"{state}_ESCAPE"

        def guard(current_state: str, char: str) -> str | None:

            # Handle ordinary string characters.
            if current_state == state:
                if char == '"':
                    return done
                if char == "\\":
                    return escape_state
                if ord(char) < 0x20:
                    return None
                return state
            # Handle escaped characters following a backslash.
            if current_state == escape_state:
                if char in ('"', "\\", "/", "b", "f", "n", "r", "t"):
                    return state
                return None
            return None

        return guard
