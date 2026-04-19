"""Scenario validation rules for ChorusLab."""

from __future__ import annotations

from dataclasses import dataclass, field

from choruslab.models.scenario import Scenario
from choruslab.providers import (
    InvalidProviderConfigError,
    OllamaProvider,
    ProviderError,
    ProviderProtocol,
    ProviderUnavailableError,
)


_SUPPORTED_PROVIDER_FACTORIES = {
    "ollama": OllamaProvider,
}


@dataclass(frozen=True)
class ValidationIssue:
    """A single actionable validation problem."""

    field: str
    message: str
    suggestion: str


@dataclass(frozen=True)
class ValidationResult:
    """Result object returned by scenario validation."""

    schema_issues: list[ValidationIssue] = field(default_factory=list)
    compatibility_issues: list[ValidationIssue] = field(default_factory=list)
    environment_issues: list[ValidationIssue] = field(default_factory=list)

    @property
    def is_valid(self) -> bool:
        """Return True when no validation issues were found."""
        return not self.issues

    @property
    def issues(self) -> list[ValidationIssue]:
        """Return all validation issues in display order."""
        return [
            *self.schema_issues,
            *self.compatibility_issues,
            *self.environment_issues,
        ]

    def merge(self, other: ValidationResult) -> ValidationResult:
        """Combine this result with another validation result."""
        return ValidationResult(
            schema_issues=[*self.schema_issues, *other.schema_issues],
            compatibility_issues=[
                *self.compatibility_issues,
                *other.compatibility_issues,
            ],
            environment_issues=[*self.environment_issues, *other.environment_issues],
        )


def validate_scenario(scenario: Scenario) -> ValidationResult:
    """Apply MVP validation rules to a loaded scenario."""
    issues: list[ValidationIssue] = []

    if not scenario.title:
        issues.append(
            ValidationIssue(
                field="title",
                message="Scenario title is required.",
                suggestion="Add a non-empty `title` field at the top of the YAML file.",
            )
        )

    if not scenario.description:
        issues.append(
            ValidationIssue(
                field="description",
                message="Scenario description is required.",
                suggestion="Add a non-empty `description` field describing the premise.",
            )
        )

    if scenario.termination.max_rounds < 1:
        issues.append(
            ValidationIssue(
                field="termination.max_rounds",
                message="`termination.max_rounds` must be at least 1.",
                suggestion="Set `termination.max_rounds` to a positive integer.",
            )
        )

    if len(scenario.characters) < 2:
        issues.append(
            ValidationIssue(
                field="characters",
                message="At least 2 characters are required.",
                suggestion="Add another character entry under `characters`.",
            )
        )

    seen_names: set[str] = set()
    duplicate_names: set[str] = set()

    for index, character in enumerate(scenario.characters):
        prefix = f"characters[{index}]"

        if not character.name:
            issues.append(
                ValidationIssue(
                    field=f"{prefix}.name",
                    message="Character name is required.",
                    suggestion="Set a non-empty `name` for this character.",
                )
            )
        elif character.name.casefold() in seen_names:
            duplicate_names.add(character.name)
        else:
            seen_names.add(character.name.casefold())

        if not character.provider:
            issues.append(
                ValidationIssue(
                    field=f"{prefix}.provider",
                    message="Character provider is required.",
                    suggestion="Set `provider` to a supported value such as `ollama`.",
                )
            )

        if not character.model:
            issues.append(
                ValidationIssue(
                    field=f"{prefix}.model",
                    message="Character model is required.",
                    suggestion="Set a non-empty `model` name for this character.",
                )
            )

        if not character.personality:
            issues.append(
                ValidationIssue(
                    field=f"{prefix}.personality",
                    message="Character personality is required.",
                    suggestion="Add a short `personality` description for this character.",
                )
            )

    for duplicate_name in sorted(duplicate_names, key=str.casefold):
        issues.append(
            ValidationIssue(
                field="characters",
                message=f"Character name `{duplicate_name}` is duplicated.",
                suggestion="Rename characters so each `name` value is unique.",
            )
        )

    return ValidationResult(schema_issues=issues)


def validate_scenario_compatibility(
    scenario: Scenario,
    *,
    providers: dict[str, ProviderProtocol] | None = None,
) -> ValidationResult:
    """Validate provider identifiers and model availability for a scenario."""
    compatibility_issues: list[ValidationIssue] = []
    environment_issues: list[ValidationIssue] = []

    normalized_providers = {
        provider_name.casefold(): provider
        for provider_name, provider in (providers or {}).items()
    }
    available_models_by_provider: dict[str, set[str] | None] = {}

    for index, character in enumerate(scenario.characters):
        prefix = f"characters[{index}]"
        provider_name = character.provider.strip()
        model_name = character.model.strip()

        if not provider_name:
            continue

        normalized_provider = provider_name.casefold()
        if (
            normalized_provider not in _SUPPORTED_PROVIDER_FACTORIES
            and normalized_provider not in normalized_providers
        ):
            compatibility_issues.append(
                ValidationIssue(
                    field=f"{prefix}.provider",
                    message=f"Unsupported provider `{provider_name}`.",
                    suggestion=(
                        "Use a supported provider identifier such as `ollama`, "
                        "or correct the `provider` value in this character entry."
                    ),
                )
            )
            continue

        if not model_name:
            continue

        if normalized_provider not in available_models_by_provider:
            try:
                provider = normalized_providers.get(normalized_provider)
                if provider is None:
                    provider = _SUPPORTED_PROVIDER_FACTORIES[normalized_provider]()

                available_models_by_provider[normalized_provider] = _expand_model_aliases(
                    provider.list_models()
                )
            except InvalidProviderConfigError as exc:
                available_models_by_provider[normalized_provider] = None
                environment_issues.append(
                    ValidationIssue(
                        field=f"providers.{normalized_provider}",
                        message=(
                            f"Could not validate provider `{provider_name}` because its "
                            f"configuration is invalid: {exc}"
                        ),
                        suggestion=(
                            "Fix the provider configuration, then rerun "
                            "`choruslab validate`."
                        ),
                    )
                )
                continue
            except ProviderUnavailableError as exc:
                available_models_by_provider[normalized_provider] = None
                environment_issues.append(
                    ValidationIssue(
                        field=f"providers.{normalized_provider}",
                        message=(
                            f"Could not reach provider `{provider_name}` to verify model "
                            f"availability: {exc}"
                        ),
                        suggestion=(
                            "Start the provider service and rerun "
                            "`choruslab validate` to complete compatibility checks."
                        ),
                    )
                )
                continue
            except ProviderError as exc:
                available_models_by_provider[normalized_provider] = None
                environment_issues.append(
                    ValidationIssue(
                        field=f"providers.{normalized_provider}",
                        message=(
                            f"Could not verify models for provider `{provider_name}`: {exc}"
                        ),
                        suggestion=(
                            "Check the provider status, then rerun "
                            "`choruslab validate`."
                        ),
                    )
                )
                continue

        available_models = available_models_by_provider[normalized_provider]
        if available_models is None or model_name in available_models:
            continue

        compatibility_issues.append(
            ValidationIssue(
                field=f"{prefix}.model",
                message=(
                    f"Model `{model_name}` is not available from provider "
                    f"`{provider_name}`."
                ),
                suggestion=_build_missing_model_suggestion(
                    provider_name=normalized_provider,
                    model_name=model_name,
                ),
            )
        )

    return ValidationResult(
        compatibility_issues=compatibility_issues,
        environment_issues=environment_issues,
    )


def _expand_model_aliases(model_names: list[str]) -> set[str]:
    """Expand provider model names into accepted lookup aliases."""
    expanded_names: set[str] = set()

    for raw_name in model_names:
        normalized_name = raw_name.strip()
        if not normalized_name:
            continue

        expanded_names.add(normalized_name)

        model_base, _, model_tag = normalized_name.partition(":")
        if model_base and model_tag:
            expanded_names.add(model_base)

    return expanded_names


def _build_missing_model_suggestion(*, provider_name: str, model_name: str) -> str:
    """Build actionable guidance for a missing model validation issue."""
    if provider_name == "ollama":
        return (
            "Run `ollama list` to inspect installed models, then either update the "
            f"scenario or pull `{model_name}` with `ollama pull {model_name}`."
        )

    return (
        "Update the scenario to a model that is available from this provider, then "
        "rerun `choruslab validate`."
    )
