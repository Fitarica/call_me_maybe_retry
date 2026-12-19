from enum import Enum
from pathlib import Path

from pydantic import (
    BaseModel,
    Field,
    RootModel,
    field_validator,
)

def validate_non_empty_str(value: str) -> str:
    """Validate required JSON key values
    
        Args:
            value: JSON value.
    
        Returns:
            str: JSON key value.
        """
    if not value.strip():
        raise ValueError("String cannot be empty or contain only whitespace")
    return value

class ParameterType(Enum):
    """Define the supported parameter and return-value data types."""
    number = "number"
    integer = "integer"
    string = "string"
    boolean = "boolean"


class ParameterDef(BaseModel):
    """Represent the type definition of a function parameter.

    Attributes:
        type: Data type required for the parameter.
    """
    type: ParameterType


class ReturnValueDef(BaseModel):
    """Represent the return-value type of a function.

    Attributes:
        type: Data type expected for the function's return value.
    """
    type: ParameterType


class FunctionDefinition(BaseModel):
    """Represent a function's name, description, parameters, and return type.

    Attributes:
        name: Name identifying the function.
        description: Description of the function's purpose.
        parameters: Mapping of parameter names to their type definitions.
        returns: Definition of the function's return-value type.
    """
    name: str = Field()
    description: str = Field()
    parameters: dict[str, ParameterDef]
    returns: ReturnValueDef

    @field_validator("name", "description")
    @classmethod
    def validate_strings(cls, value: str) -> str:
        return validate_non_empty_str(value)

    @field_validator("parameters")
    @classmethod
    def validate_parameter_names(
        cls,
        parameters: dict[str, ParameterDef]
    ) -> dict[str, ParameterDef]:

        for key in parameters:
            if not key.strip():
                raise ValueError("Parameter keys cannot be empty")

        return parameters

    _validate_name = field_validator("name")(
        validate_non_empty_str
    )

    _validate_description = field_validator("description")(
        validate_non_empty_str
    )


class PromptEntry(BaseModel):
    """Represent a single user prompt.

    Attributes:
        prompt: Text of the user request.
    """
    prompt: str = Field()

    _validate_prompt = field_validator("prompt")(
        validate_non_empty_str
    )


class PromptList(RootModel[list[PromptEntry]]):
    """Represent a validated list of user prompts."""
    pass


def load_prompts(path: Path) -> PromptList:
    """Load and validate prompts from a JSON file.

    Args:
        path: Path to the JSON file containing the prompts.

    Returns:
        A PromptList containing the validated prompt entries.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        ValidationError: If the JSON content does not match the prompt schema.
        JSONDecodeError: If the file contains invalid JSON.
    """
    with open(path, "r", encoding="utf-8") as f:
        return PromptList.model_validate_json(f.read())


class FunctionCatalog(RootModel[list[FunctionDefinition]]):
    """Represent a validated catalog of available function definitions."""
    pass


def load_catalog(path: Path) -> FunctionCatalog:
    """Load and validate function definitions from a JSON file.

    Args:
        path: Path to the JSON file containing the function definitions.

    Returns:
        A FunctionCatalog containing the validated function definitions.

    Raises:
        FileNotFoundError: If the specified file does not exist.
        ValidationError: If the JSON content does not match the catalog schema.
        JSONDecodeError: If the file contains invalid JSON.
    """
    with open(path, "r", encoding="utf-8") as f:
        return FunctionCatalog.model_validate_json(f.read())
