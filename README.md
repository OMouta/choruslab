<div align="center">
    <img src="assets/logo.png" alt="ChorusLab Logo" width="200" />
    <h1>ChorusLab</h1>
    <p><em>Multi-agent scenario simulator</em></p>
</div>

---

CLI-first, local-first multi-agent scenario simulator.

ChorusLab lets you define a YAML scenario with multiple AI characters, assign each one a local model, and run the conversation turn-by-turn in your terminal.

- `choruslab run`
- `choruslab resume`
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

You can also resume from a saved JSON transcript:

```bash
py -3 -m choruslab.cli.app resume transcripts/trolley.json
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

Run a validated scenario simulation from either a scenario YAML file or a saved JSON transcript.

```bash
py -3 -m choruslab.cli.app run scenarios/trolley.yaml --max-rounds 2 --no-color
```

Options:

- `--max-rounds`: override the scenario's configured round limit
- `--seed`: reserved reproducibility metadata field
- `--stream`: stream output when the provider supports it
- `--show-thinking` / `--hide-thinking`: show or hide model reasoning when the provider exposes it
- `--save`: write a transcript after the run
- `--output`: explicit transcript file path, with `.json` or `.md`
- `--no-color`: disable ANSI color formatting

## Interactive Run UI

When you run without `--no-color` in a real terminal, ChorusLab opens an interactive TUI.

Core controls:

- `Ctrl+O`: expand or collapse reasoning
- `A`: toggle manual round approval mode
- `D`: focus the director-note input for the next approved round
- `Enter`: approve the waiting round when manual mode is on
- `Space`: pause or resume generation
- `Ctrl+N`: add one more round to the run
- `J`: save the current transcript as JSON
- `M`: save the current transcript as Markdown
- `X`: quit the TUI
- `Ctrl+C`: guarded quit, press twice to exit
- `End`: jump back to the bottom of the transcript

Manual steering:

- In automatic mode, rounds continue on their own until the run ends.
- In manual round mode, ChorusLab waits at round boundaries until you approve the next round.
- Between approvals, you can type a director note and save it for the next round.
- Director notes are injected into the next round's prompts and recorded in transcript metadata.

### `validate`

Validate YAML structure, schema rules, provider identifiers, and model availability.

```bash
py -3 -m choruslab.cli.app validate scenarios/negotiation.yaml
```

### `resume`

Open a saved JSON transcript for review without automatically starting the next round.

```bash
py -3 -m choruslab.cli.app resume transcripts/trolley.json
```

In the interactive TUI, you can review the saved conversation first and only continue when you choose to.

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

The repository ships with four example scenarios:

- [scenarios/trolley.yaml](scenarios/trolley.yaml)
- [scenarios/courtroom.yaml](scenarios/courtroom.yaml)
- [scenarios/negotiation.yaml](scenarios/negotiation.yaml)
- [scenarios/math.yaml](scenarios/math.yaml)

These examples currently use gemma4:e4b, but you can edit the `model` field to test with any Ollama model on your machine. If your Ollama installation has different model names, run `list-models` and update the `model` fields accordingly.

## Transcript Exports

ChorusLab exports transcripts in two formats:

- JSON: machine-readable transcript with run metadata, roster, model mapping, turns, and termination reason
- Markdown: human-readable transcript with metadata and round-structured dialogue

If you pass `--save` without `--output`, ChorusLab writes a timestamped JSON transcript into the `transcripts/` directory.

Saved JSON transcripts can be loaded back into `run` to continue a conversation from the recorded state:

```bash
py -3 -m choruslab.cli.app resume transcripts/trolley-20260419T120000Z.json
```

When opening a saved JSON transcript, ChorusLab reloads the original scenario from the transcript's `config_reference`, restores the transcript and turn order, and lets you decide whether to continue from the next speaker.

## Prompt Behavior

Each character prompt includes:

- the scenario title, description, scene setup, and rules
- the character's personality, goals, style, and private knowledge
- a recent transcript window
- the current round number and rounds remaining
- an optional director note for the current round

This helps models know when a run is nearing the end so they can wrap up more cleanly.

## Development

Run the test suite:

```bash
py -3 -m unittest discover -s tests -v
```
