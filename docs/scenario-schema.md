# Scenario Schema

ChorusLab scenarios are YAML files that describe the premise, rules, termination settings, and character roster for a simulation.

## Top-Level Fields

| Field | Required | Type | Notes |
| --- | --- | --- | --- |
| `title` | Yes | string | Human-readable scenario name. |
| `description` | Yes | string | Core scenario premise. |
| `scene_setup` | No | string | Extra context for the opening state. |
| `rules` | No | list of strings | Scenario-wide constraints included in prompts. |
| `termination` | Yes | object | Must include `max_rounds`. |
| `initial_world_state` | No | object | Reserved basic world-state payload. |
| `characters` | Yes | list | Minimum 2 character entries. |

## Termination

| Field | Required | Type | Notes |
| --- | --- | --- | --- |
| `max_rounds` | Yes | integer | Must be at least `1`. |
| `stop_conditions` | No | list of strings | Reserved for future expansion. |

## Character Fields

| Field | Required | Type | Notes |
| --- | --- | --- | --- |
| `name` | Yes | string | Must be unique across characters. |
| `provider` | Yes | string | Current built-in provider support is `ollama`. |
| `model` | Yes | string | Must be available from the configured provider when reachable. |
| `personality` | Yes | string | Used in prompt construction. |
| `goals` | No | list of strings | Character motivations. |
| `style` | No | string | Speaking style. |
| `private_knowledge` | No | string | Hidden information for that character only. |
| `visibility_rules` | No | list of strings | Reserved for future visibility handling. |
| `temperature` | No | number | Optional provider generation setting. |
| `model_params` | No | object | Optional provider-specific generation options. |

## Minimal Example

```yaml
title: Trolley Problem
description: A runaway trolley is heading toward five people tied to a track.
scene_setup: Three participants are standing beside the switch as the trolley approaches.
rules:
  - Stay in character.
  - Keep each reply under 120 words.
termination:
  max_rounds: 4
characters:
  - name: Utilitarian
    provider: ollama
    model: gemma4:e4b
    personality: Cold, analytical, and outcome-focused.
    goals:
      - Argue for the choice that saves the greatest number of lives.
    style: Precise and direct.
    private_knowledge: Believes moral consistency requires choosing the outcome with the fewest total deaths.

  - name: Witness
    provider: ollama
    model: gemma4:e4b
    personality: Emotional, frightened, and personally invested.
    goals:
      - Protect the person on the side track.
    style: Natural and emotionally charged.
    private_knowledge: The lone person on the side track is their brother.
```

## Built-In Examples

The repository includes ready-to-run samples:

- [../scenarios/trolley.yaml](../scenarios/trolley.yaml)
- [../scenarios/courtroom.yaml](../scenarios/courtroom.yaml)
- [../scenarios/negotiation.yaml](../scenarios/negotiation.yaml)
- [../scenarios/math.yaml](../scenarios/math.yaml)
