
"""Runtime state machine for constrained JSON generation."""

from src.function_state import FunctionStateMachine
from src.param_state import Guard


class InvalidStateTransition(Exception):
    """Raised when a token cannot be consumed from the current state."""


class StateMachine:
    """Manage constrained JSON generation using global and function-specific finite state machines.

    Track the current grammar state, validate token transitions, manage
    function-specific parameter states, and commit valid transitions.
    """
    def __init__(
        self,
        initial: str,
        transitions: dict[str, dict[str, str]],
        function_states: dict[str, FunctionStateMachine] | None = None,
    ):
        """Initialize the state machine and its transition contexts.

        Args:
            initial: Initial state of the global state machine.
            transitions: Mapping of states to their valid character transitions
                and corresponding next states.
            function_states: Optional mapping of function names to their
                function-specific state machines.
        """
        self._state: str = initial
        self._transitions = transitions
        self._function_states = function_states or {}
        self._active_fn_state: str | None = None
        self._selected_fn_name: str | None = None
        self._guards: dict[str, Guard] = {}

    @property
    def current(self) -> str:
        """Return the current state of the global or active function state machine.

        Returns:
            str: Current state identifier.
        """
        return self._state

    def _get_transitions(
        self,
        active_fn_state: str | None,
    ) -> dict[str, dict[str, str]]:
        """Retrieve the transition table for the specified FSM context.

        Args:
            active_fn_state: Name of the active function state machine, or None
                to select the global transition table.

        Returns:
            dict[str, dict[str, str]]: Transition table for the selected context.
        """
        if active_fn_state is None:
            return self._transitions
        return self._function_states[active_fn_state].transitions

    def _get_guards(
        self,
        active_fn_state: str | None,
    ) -> dict[str, Guard]:
        """Retrieve the guard functions for the specified FSM context.

        Args:
            active_fn_state: Name of the active function state machine, or None
                to select the global guards.

        Returns:
            dict[str, Guard]: Guard functions indexed by state identifier.
        """
        if active_fn_state is None:
            return self._guards # TODO why should I return guards if function is not active?
        return self._function_states[active_fn_state].guards

    def _requires_token_boundary(self) -> bool:
        """Check whether the current state requires single-character tokens.

        Returns:
            bool: True if the current state requires a token boundary.
        """
        return self.current.endswith("_STR_OPENING_QUOTE")

    def _transitions_table(self) -> dict[str, dict[str, str]]:
        """Return the transition table for the currently active FSM context.

        Returns:
            dict[str, dict[str, str]]: Active transition table.
        """
        return self._get_transitions(self._active_fn_state)

    def _guards_for_value_transitions(self) -> dict[str, Guard]:
        """Return the guards for the currently active FSM context.

        Returns:
            dict[str, Guard]: Active guard functions indexed by state identifier.
        """
        return self._get_guards(self._active_fn_state)

    def has_guards(self) -> bool:
        """Check whether the current state has an associated guard.

        Returns:
            bool: True if the current state has an active guard.
        """
        return self._state in self._guards_for_value_transitions()

    def available_tokens(self) -> list[str]:
        """Retrieve the valid direct transition labels from the current state.

        Returns:
            list[str]: Labels of available direct transitions.
        """
        return list(self._transitions_table().get(self._state, {}))

    def _consume_char(
        self,
        char: str,
        state: str,
        active_fn_state: str | None,
        selected_fn_name: str | None,
    ) -> tuple[str, str | None, str | None] | None:
        """Simulate consuming one character within an FSM context.

        Resolve explicit transitions or guard-based transitions, update the
        simulated function context when entering or leaving parameter states,
        and track the selected function name.

        Args:
            char: Character to consume.
            state: Current state in the simulated FSM context.
            active_fn_state: Name of the active function state machine, or None.
            selected_fn_name: Name of the selected function, if already identified.

        Returns:
            tuple[str, str | None, str | None] | None: Updated state, active
                function state, and selected function name. Returns None if
                the character cannot be consumed.
        """

        # Select the transition table for the simulated function context.
        table = self._get_transitions(active_fn_state)
        transitions = table.get(state, {})
        next_state: str | None = None
        # Prefer an explicit transition over a guard.
        if char in transitions:
            next_state = transitions[char]
        else:
            # A guard may accept a character and determine the next state.
            guards = self._get_guards(active_fn_state)
            guard = guards.get(state)

            if guard is None:
                return None

            next_state = guard(state, char)

            if next_state is None:
                return None

        # Record the selected function when its closing quote is consumed.
        if state.startswith("TRIE_FN_DONE_") and char == '"':
            selected_fn_name = state.removeprefix("TRIE_FN_DONE_")

        state = next_state

        # Enter the selected function's parameter FSM.
        if state == "OBJ_PARAMS_START":
            if selected_fn_name is None:
                return None

            if selected_fn_name not in self._function_states:
                return None

            active_fn_state = selected_fn_name
            state = self._function_states[active_fn_state].initial

        # Return to the global FSM after the parameters object closes.
        if state == "OBJ_ROOT_CLOSING_BRACE":
            active_fn_state = None

        return state, active_fn_state, selected_fn_name

    def _consume_token(
        self,
        token: str,
    ) -> tuple[str, str | None, str | None] | None:
        """Simulate consuming an entire token without modifying the FSM.

        Process each character using local copies of the current state and
        function context. Tokens may traverse multiple grammar states and
        cross between the global and function-specific state machines.

        Args:
            token: Token to validate and consume.

        Returns:
            tuple[str, str | None, str | None] | None: Candidate state,
                active function state, and selected function name if the
                entire token is valid. Returns None otherwise.
        """

        if not token:
            return None

        if self._requires_token_boundary() and len(token) != 1:
            return None

        # Work with local copies of the current FSM context.
        state = self._state
        active_fn_state = self._active_fn_state
        selected_fn_name = self._selected_fn_name

        # Consume each character using the copied context.
        for char in token:
            result = self._consume_char(
                char,
                state,
                active_fn_state,
                selected_fn_name,
            )

            if result is None:
                return None

            state, active_fn_state, selected_fn_name = result

        # Return the candidate context without modifying the real FSM.
        return state, active_fn_state, selected_fn_name

    def can_transition(self, token: str) -> bool:
        """Check whether an entire token can be consumed from the current state.

        Args:
            token: Token to validate.

        Returns:
            bool: True if the entire token can be consumed without an invalid
                transition; otherwise, False.
        """
        return self._consume_token(token) is not None

    def transition(self, token: str) -> None:
        """Consume a token and commit the resulting FSM context.

        Validate the entire token before updating the current state.
        Raise InvalidStateTransition if any character produces an invalid
        transition.

        Args:
            token: Token to consume and commit.

        Raises:
            InvalidStateTransition: If the token cannot be consumed from
                the current state.
        """
        result = self._consume_token(token)

        if result is None:
            raise InvalidStateTransition(
                f"Invalid token {token!r} from state {self._state}"
            )
        # Commit the previewed context to class state after successful consumption.
        (
            self._state,
            self._active_fn_state,
            self._selected_fn_name,
        ) = result
