from dataclasses import dataclass


@dataclass
class JSONGrammar:
    """Generate finite-state machine transitions for JSON grammar elements.

    Provides utilities for constructing character-level transitions used
    to recognise fixed JSON keys.
    """

    @staticmethod
    def generate_json_key_transitions(
        prefix: str,
        text: str,
        done: str,
    ) -> dict[str, dict[str, str]]:
        """Generate character-level transitions for a fixed JSON key.

        Args:
            prefix: Prefix used to identify the generated FSM states.
            text: JSON key text to represent as character-level transitions.
            done: State to enter after consuming the final character.

        Returns:
            A dictionary mapping FSM states to character-to-next-state
            transitions.
        """

        transitions: dict[str, dict[str, str]] = {}
        for position, char in enumerate(text):
            # Create a state for the current character.
            state = f"{prefix}_{position}"
            # Move to the next character or the completed-key state.
            next_state = (
                f"{prefix}_{position + 1}" if position + 1 < len(text) else done
            )
            # Consume exactly one character per transition.
            transitions[state] = {char: next_state}
        return transitions
