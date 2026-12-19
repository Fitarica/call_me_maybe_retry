from dataclasses import dataclass

from src.grammars.parameter_grammar import Guard
from src.models.input import FunctionCatalog, ParameterType
from src.param_state import KeyValueParamStateMachine


@dataclass
class FunctionStateMachine:
    """Represent the JSON grammar and parameter metadata for a function.

    Store the initial state, character transitions, validation guards,
    and parameter types required to generate a function's arguments.
    """
    initial: str
    transitions: dict[str, dict[str, str]]
    guards: dict[str, Guard]
    parameter_types: dict[str, ParameterType]

    @staticmethod
    def generate_fn_states(
        catalog: FunctionCatalog
    ) -> dict[str, "FunctionStateMachine"]:
        """Generate function-specific state machines from a function catalog.

        Build a parameter state machine for each function using its declared
        parameter names and types, then collect the resulting grammar and
        metadata into a mapping indexed by function name.

        Args:
            catalog: Catalog containing function definitions and their parameters.

        Returns:
            dict[str, FunctionStateMachine]: Mapping of function names to their
                corresponding parameter state machines.
        """
        fn_states = {}
        for fn in catalog.root:
            parameters_kv = KeyValueParamStateMachine.generate_fn_params_state_transitions(
                {k: v.type for k, v in fn.parameters.items()}
            )
            fn_states[fn.name] = FunctionStateMachine(
                initial=parameters_kv.initial,
                transitions=parameters_kv.transitions,
                guards=parameters_kv.guards,
                parameter_types=parameters_kv.parameter_types
            )
        return fn_states
