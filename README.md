<div align="center">
    <img src="assets/logo.png" alt="ChorusLab Logo" width="200" />
    <h1>ChorusLab</h1>
    <p><em>Multi-agent scenario simulator</em></p>
</div>

---

CLI-first, local-first multi-agent scenario simulator.

ChorusLab lets you define a YAML scenario with multiple AI characters, assign each one a local model, and run the conversation turn-by-turn in your terminal.

- `choruslab run`
- `choruslab validate`
- `choruslab list-models`
- `choruslab doctor`

## Quickstart

### 1. Install the project

```bash
py -3 -m pip install -e .
```

### 2. Make sure Ollama is running

ChorusLab uses Ollama for local inference. Start Ollama, then confirm your local models:

```bash
py -3 -m choruslab.cli.app doctor
py -3 -m choruslab.cli.app list-models
```

### 3. Validate a built-in scenario

```bash
py -3 -m choruslab.cli.app validate scenarios/trolley.yaml
```

### 4. Run a scenario

```bash
py -3 -m choruslab.cli.app run scenarios/trolley.yaml
```

### 5. Save a transcript

Save JSON to the default `transcripts/` directory:

```bash
py -3 -m choruslab.cli.app run scenarios/trolley.yaml --save
```

Save to a specific file. Use `.json` or `.md` to choose the export format:

```bash
py -3 -m choruslab.cli.app run scenarios/trolley.yaml --save --output transcripts/trolley.json
py -3 -m choruslab.cli.app run scenarios/trolley.yaml --save --output transcripts/trolley.md
```

## Commands

### `run`

Run a validated scenario simulation.

```bash
py -3 -m choruslab.cli.app run scenarios/trolley.yaml --max-rounds 2 --no-color
```

Options:

- `--max-rounds`: override the scenario's configured round limit
- `--seed`: reserved reproducibility metadata field
- `--stream`: stream output when the provider supports it
- `--save`: write a transcript after the run
- `--output`: explicit transcript file path, with `.json` or `.md`
- `--no-color`: disable ANSI color formatting

### `validate`

Validate YAML structure, schema rules, provider identifiers, and model availability.

```bash
py -3 -m choruslab.cli.app validate scenarios/negotiation.yaml
```

### `list-models`

List locally available Ollama models.

```bash
py -3 -m choruslab.cli.app list-models
```

### `doctor`

Run environment diagnostics for Ollama reachability, Python dependencies, terminal color support, and transcript output writability.

```bash
py -3 -m choruslab.cli.app doctor
```

## Scenario Files

Scenario files are YAML documents with:

- top-level metadata such as `title`, `description`, and optional `scene_setup`
- `rules` as a list of scenario-wide constraints
- `termination.max_rounds` to control when the run stops
- `characters`, with at least two unique character entries

Each character supports:

- `name`
- `provider`
- `model`
- `personality`
- `goals`
- `style`
- `private_knowledge`
- optional `visibility_rules`, `temperature`, and `model_params`

See [docs/scenario-schema.md](docs/scenario-schema.md) for the full schema reference and a complete example.

## Built-In Scenarios

The repository ships with three example scenarios:

- [scenarios/trolley.yaml](scenarios/trolley.yaml)
- [scenarios/courtroom.yaml](scenarios/courtroom.yaml)
- [scenarios/negotiation.yaml](scenarios/negotiation.yaml)

These examples currently use the model names available in this repository's default setup. If your Ollama installation has different model names, run `list-models` and update the `model` fields accordingly.

## Transcript Exports

ChorusLab exports transcripts in two formats:

- JSON: machine-readable transcript with run metadata, roster, model mapping, turns, and termination reason
- Markdown: human-readable transcript with metadata and round-structured dialogue

If you pass `--save` without `--output`, ChorusLab writes a timestamped JSON transcript into the `transcripts/` directory.

## Development

Run the test suite:

```bash
py -3 -m unittest discover -s tests -v
```
