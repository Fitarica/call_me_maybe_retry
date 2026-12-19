import json
from pathlib import Path
from typing import cast
from llm_sdk import Small_LLM_Model  # type: ignore[attr-defined]


class LLM:
    """Provide an interface for model inference, tokenization, and vocabulary lookup.

    Load the language model and its vocabulary, maintain bidirectional
    token-to-ID mappings, and expose methods for encoding, decoding,
    and retrieving next-token logits.
    """
    def __init__(self) -> None:
        """Initialize the language model and load its vocabulary.

        Instantiate the underlying model, load its vocabulary file, and build
        mappings between token IDs and normalized token strings.
        """
        self._model = Small_LLM_Model()
        self.vocabulary = json.loads(
            Path(self._model.get_path_to_vocab_file()).read_text(encoding="utf-8")
        )
        self._ids_to_token: dict[int, str] = {
            int(v): k.replace("Ġ", " ") for k, v in self.vocabulary.items()
        }
        self._token_to_ids: dict[str, int] = {
            token: token_id for token_id, token in self._ids_to_token.items()
        }
        self._all_tokens: list[str] = list(self._token_to_ids.keys())

    def id_to_token(self, token_id: int) -> str:
        """Convert a token ID into its corresponding vocabulary string.

        Args:
            token_id: Integer identifier of the vocabulary token.

        Returns:
            str: Normalized token string corresponding to the given ID.

        Raises:
            KeyError: If the token ID does not exist in the vocabulary.
        """
        return self._ids_to_token[token_id]

    def token_to_id(self, token: str) -> int:
        """Retrieve the vocabulary ID associated with a token string.

        Args:
            token: Normalized vocabulary token string.

        Returns:
            int: Integer identifier associated with the token.

        Raises:
            KeyError: If the token does not exist in the vocabulary.
        """
        return self._token_to_ids[token]

    def has_token(self, token: str) -> bool:
        """Check whether a token exists in the vocabulary.

        Args:
            token: Token string to look up.

        Returns:
            bool: True if the token exists in the vocabulary; otherwise, False.
        """
        return token in self._token_to_ids

    def get_all_tokens(self) -> list[str]:
        """Retrieve all normalized token strings in the vocabulary.

        Returns:
            list[str]: List of vocabulary token strings.
        """
        return self._all_tokens

    def get_path_to_vocabulary(self) -> str:
        """Retrieve the filesystem path to the model vocabulary file.

        Returns:
            str: Path to the vocabulary file.
        """
        return cast(str, self._model.get_path_to_vocab_file())

    def encode(self, text: str) -> list[int]:
        """Encode a text string into a flat list of token IDs.

        Normalize the model output into a one-dimensional list, removing
        the batch dimension when the returned tensor contains one.

        Args:
            text: Input text to tokenize.

        Returns:
            list[int]: Token IDs representing the input text.
        """
        result = self._model.encode(text).tolist()
        if result and isinstance(result[0], list):
            return cast(list[int], result[0])
        return cast(list[int], result)

    def next_logits(self, input_ids: list[int]) -> list[float]:
        """Retrieve the model's logits for the next token.

        Args:
            input_ids: Token IDs representing the current model input context.

        Returns:
            list[float]: Logit scores for the next token across the vocabulary.
        """
        return cast(list[float], self._model.get_logits_from_input_ids(input_ids))

    def decode(self, ids: list[int]) -> str:
        """Decode a sequence of token IDs into a text string.

        Args:
            ids: Sequence of vocabulary token IDs to decode.

        Returns:
            str: Text reconstructed from the supplied token IDs.
        """
        return cast(str, self._model.decode(ids))
