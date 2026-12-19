from typing_extensions import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    RootModel,
    model_validator,
)


class FunctionCall(BaseModel):
    """Represent a validated function call generated from a user prompt.

    Attributes:
        prompt: Original user request associated with the function call.
        name: Name of the function to execute. Must start with ``fn_``.
        parameters: Mapping of parameter names to their corresponding values.
    """
    model_config = ConfigDict(extra="forbid")

    prompt: str = Field()
    name: str = Field()
    parameters: dict[str, str | int | float | bool]

    @model_validator(mode="after")
    def check_func_name(self) -> Self:
        """Validate that the function name uses the required prefix.

        Returns:
            The validated FunctionCall instance.

        Raises:
            ValueError: If the function name does not start with ``fn_``.
        """
        if not self.name.startswith("fn_"):
            raise ValueError("Function name must start with fn_")
        return self


class FunctionCallList(
    RootModel[list[FunctionCall]]
):
    """Represent a validated list of function calls.

    Each item in the root list must be a valid FunctionCall instance.
    """
    pass
