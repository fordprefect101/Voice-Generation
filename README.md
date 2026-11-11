# Place Podcasts

Turns a place and whatever you know about it into a 4–5 minute audio episode in
which two hosts talk about it. Languages: English, Hinglish, Spanish.

Everything runs on this Mac except where noted. The full plan is in `PLAN.md`;
what has been done and decided is in `PROGRESS.md`.

## One-time setup

The project uses a separate Python environment for the voice and speech models,
called `.venv-mlx`. MLX is Apple's framework for running AI models on Apple chips.

```bash
uv venv .venv-mlx --python 3.12 --managed-python
uv pip install --python .venv-mlx/bin/python -r requirements-mlx.txt
```

Always pass `--python .venv-mlx/bin/python` to `uv pip`. Without it, uv can install
into a different environment by mistake.

Writing-model calls (research, writing, judging) need a working key in `.env`:

```
OPENAI_API_KEY=...        # or: LLM_PROVIDER=anthropic and ANTHROPIC_API_KEY=...
LLM_MODEL=...             # the model name to use
LLM_SPEND_LIMIT=5         # stop when the estimated spend passes this many US dollars
```

Spend is tracked in `output/llm_spend.json`.

## Making an episode

1. **Add what you know.** Put any notes or data for the place in `places/<place>/source/`.
   Any text format works.
2. **Run the episode command.**

   ```bash
   .venv-mlx/bin/python run_episode.py <place> --lang hing --run <run-name>
   ```

   `<place>` is a short name like `amber-fort`. `--lang` is `hing`, `en` or `es`.
   `<run-name>` is any folder name, for example `2026-11-20-hing`.
3. **Listen.** The result is `places/<place>/runs/<run-name>/episode.mp3`.

The command goes through these stages. Each one saves a file in the run folder:

| Stage | What it does | File |
|---|---|---|
| research | Reads your data, searches the web, lists facts with sources | `places/<place>/dossier.json`, `names.yaml` |
| angle | Picks the hook and the story beats | `angle.json` |
| write | Writes the conversation, then critiques and rewrites it | `script.json` |
| script_eval | Checks facts, names, length, language mix; scores with the judge | `script_eval.json` |
| direct | Sets pauses (and delivery tags where the language uses them) | `directed.json` |
| pronounce | Swaps names for spellings the voice says correctly | `spoken.json` |
| voice | Speaks every line, checks it by listening back, retries failures | `clips/`, `audio_eval.json` |
| assemble | Joins the clips with natural gaps and background sound | `episode.mp3` |

A stage whose file already exists is skipped, so a stopped run picks up where it left off.
To redo a stage and everything after it, add `--from <stage>`, for example `--from voice`.

## Checking things

| Command | What it does |
|---|---|
| `run_audio_eval.py <manifest>` | Scores a set of clips for clarity, names and audio problems |
| `run_name_check.py <place> --lang hing` | Tests every name of a place before making an episode |
| `evals/script_checks.py <script.json>` | Runs the hard checks on one script |
| `run_bakeoff.py round A` | Re-runs a voice comparison round |
| `evals/run_trial.py --asr <model>` | Proves the listen-back check still tells right from wrong |

## When a new voice model comes out

1. Add one file in `pipeline/backends/` with the same inputs and outputs as `maya_mlx.py`.
2. Add a setup for it in `evals/hinglish_matrix.yaml` and run `run_bakeoff.py round A --only <setup>`.
3. Compare the reports, then listen on a blind page (`evals/build_blind_page.py`).
4. If it wins, change `config/languages/<lang>.yaml`.

## Folders

| Folder | Holds |
|---|---|
| `places/` | One folder per place: data, fact sheet, names, runs |
| `config/` | Hosts, writing rules, pronunciations, voice settings per language |
| `pipeline/` | The stages; `pipeline/backends/` has one file per voice engine |
| `evals/` | All checking and scoring code, test lines, ratings |
| `voices/refs/` | Reference clips that the voice engines copy |
| `output/` | Comparison runs, listening pages, logs |
