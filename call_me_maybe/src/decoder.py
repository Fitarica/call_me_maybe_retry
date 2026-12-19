import numpy as np

from src.automation import StateMachine
from src.llm import LLM
from src.models.input import FunctionCatalog
from src.prompt_builder import build_prompt


def debug_decode_start(prompt: str) -> None:
    """Print the beginning of a decoding request."""
    print(f"\n[DECODE START] {prompt!r}", flush=True)


def debug_token_selection(
    llm: LLM,
    logits: list[float],
    allowed_ids: set[int],
    selected_id: int,
    top_k: int = 15,
) -> None:
    """Print the highest-scoring allowed tokens and the selected token."""

    ranked_ids = sorted(
        allowed_ids,
        key=lambda token_id: logits[token_id],
        reverse=True,
    )

    print("\n--- TOKEN SELECTION DEBUG ---")
    print(f"Allowed candidates: {len(allowed_ids)}")
    print(f"Selected ID: {selected_id}")
    print(f"Selected token: {llm.id_to_token(selected_id)!r}")
    print(f"Selected logit: {logits[selected_id]:.4f}")

    print(f"\nTop {top_k} allowed tokens:")
    for rank, token_id in enumerate(ranked_ids[:top_k], start=1):
        token = llm.id_to_token(token_id)
        print(
            f"{rank:2}. ID={token_id:<6} "
            f"logit={logits[token_id]:>10.4f} "
            f"token={token!r}"
        )

    print("-----------------------------\n")


def debug_prompt_context(prompt: str, state: str) -> None:
    """Print the prompt and FSM state for a debugging checkpoint."""
    print(f"[DEBUG] Prompt: {prompt!r}")
    print(f"[DEBUG] State: {state}")


def debug_state_before_transition(state: str) -> None:
    """Print the FSM state before consuming a token."""
    print(f"State machine current {state}", flush=True)


def debug_token_transition(
    state: str,
    token: str,
    generated: str,
) -> None:
    """Print the result of consuming a token."""
    print(f"State: {state}", flush=True)
    print(f"Selected token: {token!r}", flush=True)
    print(f"Generated so far: {generated!r}", flush=True)


def debug_decode_complete(
    steps: int,
    token_count: int,
    state: str,
) -> None:
    """Print decoding completion statistics."""
    print(
        f"[STEPS] {steps} steps, "
        f"{token_count} tokens, state={state}",
        flush=True,
    )


def _filter_str_tokens(
    sm: StateMachine,
    llm: LLM,
    cache: dict[tuple[str | None, str], frozenset[str]],
) -> set[str]:
    """Filter vocabulary tokens to retain only those valid in the current FSM state.

    Cache valid tokens by active function state and current grammar state
    to avoid repeatedly evaluating the entire vocabulary.

    Args:
        sm: State machine used to validate token transitions.
        llm: Language model providing the vocabulary tokens.
        cache: Mapping of FSM context keys to previously validated tokens.

    Returns:
        set[str]: Vocabulary tokens that can be consumed from the current state.
    """
    cache_key = (sm._active_fn_state, sm.current)

    cached = cache.get(cache_key)
    if cached is None:
        cached = frozenset(
            token
            for token in llm.get_all_tokens()  # TODO I shall not get all?
            if sm.can_transition(token)
        )
        cache[cache_key] = cached

    return set(cached)


def _filter_token_ids(
    llm: LLM,
    allowed_str_tokens: set[str],
) -> set[int]:
    """Convert valid vocabulary strings into their corresponding token IDs.

    Args:
        llm: Language model providing token-to-ID mappings.
        allowed_str_tokens: Vocabulary strings accepted by the state machine.

    Returns:
        set[int]: Token IDs corresponding to valid vocabulary strings.
    """
    return {
        llm.token_to_id(token)
        for token in allowed_str_tokens
        if llm.has_token(token)
    }


def _find_next_token_id(
    logits: list[float],
    allowed_token_ids: set[int],
) -> int:
    """Select the highest-scoring token among grammar-valid token IDs.
    
        Mask logits for disallowed tokens with negative infinity before
        selecting the token with the highest remaining logit.

        Args:
            logits: Model logits for the next token in the vocabulary.
            allowed_token_ids: Token IDs permitted by the grammar.

        Returns:
            int: Token ID with the highest logit among the allowed tokens.
    """
    logits_arr = np.asarray(logits, dtype=np.float64)

    # All tokens are initially invalid.
    masked_logits = np.full_like(logits_arr, -np.inf)

    # Preserve the model logits only for grammar-valid token IDs.
    allowed_arr = np.fromiter(
        allowed_token_ids,
        dtype=np.intp,
        count=len(allowed_token_ids),
    )
    masked_logits[allowed_arr] = logits_arr[allowed_arr]

    # Select the highest-scoring token after masking.
    return int(np.argmax(masked_logits))


def decode_token(
    llm: LLM,
    catalog: FunctionCatalog,
    sm: StateMachine,
    prompt: str,
    max_tokens: int = 128,
) -> str:
    """Generate a grammar-constrained JSON function call from a natural language prompt.

    Build the model prompt, iteratively select grammar-valid tokens,
    and update the state machine until the generated JSON reaches the
    ACCEPT state or the maximum token limit is reached.

    Args:
        llm: Language model responsible for tokenization and next-token logits.
        catalog: Function catalog containing available function definitions.
        sm: State machine defining the valid JSON grammar and transitions.
        prompt: Natural language instruction describing the desired function call.
        max_tokens: Maximum number of tokens to generate. Defaults to 128.

    Returns:
        str: Generated JSON function call as a decoded string.

    Raises:
        RuntimeError: If no valid tokens are available or the maximum token
            limit is reached before the grammar reaches the ACCEPT state.
    """
    print(f"\n[DECODE START] {prompt!r}", flush=True)  # TODO remove
    prompt_text = build_prompt(catalog, prompt)
    prompt_input_ids = llm.encode(prompt_text)

    selected_ids: list[int] = []
    cache: dict[tuple[str | None, str], frozenset[str]] = {}

    for step in range(max_tokens):
        # Find every vocabulary token that respect the grammar.
        allowed_str_tokens = _filter_str_tokens(sm, llm, cache)
        # Convert valid vocabulary strings into token IDs.
        allowed_ids = _filter_token_ids(llm, allowed_str_tokens)
        if not allowed_ids:
            raise RuntimeError(
                f"No allowed tokens at state {sm.current}"
            )
        if len(allowed_ids) == 1:
            next_id = next(iter(allowed_ids))
        else:
            # Obtain the model's logits for the next token.
            logits = llm.next_logits(prompt_input_ids + selected_ids)
            # Mask invalid logits and select the best remaining token.
            next_id = _find_next_token_id(logits, allowed_ids)
        """
        if sm.current in {
            "KEY_PARAM_name_DONE",
            "VAL_PARAM_name_STR_OPENING_QUOTE",
            "VAL_PARAM_name_STR",
        }:
            debug_prompt_context(prompt, sm.current)
            debug_token_selection(llm, logits, allowed_ids, next_id)
        """
        if sm.current in {
            "VAL_PARAM_path_STR",
            "VAL_PARAM_template_STR",
        }:
            debug_token_selection(llm, logits, allowed_ids, next_id)
        # Obtain the selected token's normalized vocabulary string.
        next_str = llm.id_to_token(next_id)
        debug_state_before_transition(sm.current)
        # Commit the selected token to the state machine.
        sm.transition(next_str)

        # Add the selected token ID to the generation context.
        selected_ids.append(next_id)

        debug_token_transition(
            sm.current,
            next_str,
            llm.decode(selected_ids),
        )

        # Stop only after the complete JSON grammar is accepted.
        if sm.current == "ACCEPT":
            print(
                f"[STEPS] {step + 1} steps, "
                f"{len(selected_ids)} tokens, state={sm.current}",
                flush=True,
            )
            return llm.decode(selected_ids)

    raise RuntimeError(
        f"Maximum token limit ({max_tokens}) reached "
        f"without completing JSON. Current state: {sm.current}"
    )
