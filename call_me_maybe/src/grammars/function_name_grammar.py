from dataclasses import dataclass


class TrieNode:
    """Represent a node in a function-name Trie.

    Attributes:
        final: Complete function name if this node marks the end of a name;
            otherwise None.
        intermediates: Mapping of characters to child Trie nodes.
    """
    def __init__(self) -> None:
        self.final: str | None = None
        self.intermediates: dict[str, "TrieNode"] = {}


@dataclass
class FnNameGrammar:
    """Generate FSM transitions from a Trie of available function names."""

    @staticmethod
    def _get_state_string(node: TrieNode, prefix: str) -> str:
        """Determine the FSM state name corresponding to a Trie node.

        Args:
            node: Trie node whose FSM state is being determined.
            prefix: Characters forming the path from the Trie root to the node.

        Returns:
            The completed-function state if the node marks a function name;
            otherwise, the state associated with the current prefix.
        """
        if node.final is not None:
            return f"TRIE_FN_DONE_{node.final}"
        return f"TRIE_FN_{prefix}"

    def dfs(
        self,
        node: TrieNode,
        prefix: str,
        transitions: dict[str, dict[str, str]],
    ) -> None:
        """Traverse the Trie recursively and generate FSM transitions.

        Args:
            node: Current Trie node being visited.
            prefix: Characters forming the path from the root to this node.
            transitions: FSM transition table to populate.

        Returns:
            None.
        """
        # determine current node FSM state.
        state = self._get_state_string(node, prefix)
        # create an FSM state corresponding to the current Trie node.
        transitions.setdefault(state, {})
        if node.final is not None:
            transitions[state]['"'] = "VAL_NAME_STR_DONE"

        for char, child_node in node.intermediates.items():
            child_prefix = f"{prefix}{char}"
            # determine child node FSM state.
            child_state = self._get_state_string(child_node, child_prefix)
            # transitions to child state
            transitions[state][char] = child_state
            self.dfs(child_node, child_prefix, transitions)

    def generate_function_name_transitions(
        self,
        function_names: list[str],
    ) -> dict[str, dict[str, str]]:
        """Build a Trie and generate FSM transitions for function names.

        Args:
            function_names: Available function names to represent in the Trie.

        Returns:
            A dictionary mapping FSM states to character-to-next-state
            transitions. Completed function names transition to the state
            that accepts the closing quotation mark.

        Raises:
            ValueError: If any function name is empty.
        """

        # each node stores its final function name and its child nodes.
        root: TrieNode = TrieNode()
        # build the trie, sharing common prefixes between function names.
        for function_name in function_names:
            if not function_name:
                raise ValueError("Function names cannot be empty")
            node = root
            for char in function_name:
                node.intermediates.setdefault(
                    char,
                    TrieNode(),
                )
                node = node.intermediates[char]
            node.final = function_name
        transitions: dict[str, dict[str, str]] = {
            "TRIE_FN_": {},
        }
        FnNameGrammar.dfs(self, root, "", transitions)
        return transitions
