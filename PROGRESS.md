# Progress — PLAN.md run

Branch: `place-podcasts-plan` (local commits per phase, never pushed).
Started 2026-11-11.

## Status

| Phase | State | Notes |
|---|---|---|
| 1 Listen-back | done | trial passed, see Scores |
| 2 Hinglish voice test | in progress | audition, refs, Fish smoke test, Round A done; Round B running; Round C episodes queued |
| 4 Research | in progress | Chokhi Dhani + Amber Fort fact sheets and names done in-session; golden set chosen; research.py written, blocked on API key |
| 5 Writer | in progress | angle/writer/critic code written (blocked on key); Hinglish Chokhi Dhani script written in-session, passes hard checks |
| 6 Script evals | in progress | hard checks + judge + calibration code; 12 calibration scripts + H4 rating page built |
| 7 Names | in progress | pronunciations split per language; run_name_check.py written |
| 8 Delivery | not started | |
| 3 English on Mac | not started | |
| 9 Spanish | not started | |
| 10 Batch | in progress | run_episode.py (all stages, skip/resume) written |

## Incidents

- 2026-11-11: `uv venv .venv-mlx` failed (Homebrew python3.12 rejected by uv), and the following
  `uv pip install` fell through into the existing `.venv`, upgrading transformers 4.57.3→5.22.2,
  tokenizers 0.22.2→0.23.3, huggingface_hub 0.36.2→2.4.0, hf-xet 1.6.0→1.8.0 and adding 17 packages.
  Restored: original versions reinstalled (identified from uv cache dates, all Aug 31), the 17 added
  packages removed, `import qwen_tts` checked OK. Lesson: always pass `--python <venv>/bin/python`.
- Maya download with the default Xet method stalled at 1.86 GB. Restarted with `HF_HUB_DISABLE_XET=1`.

## Decisions (left open by the plan)

- `.venv-mlx` uses uv-managed Python 3.12.14 (Homebrew 3.12 rejected by uv).
- Models chosen within the 20 GB download budget: Maya 2 8-bit (3.3 GB), Fish S2 Pro 8-bit (6.7 GB),
  Whisper large-v3-turbo (1.6 GB) and large-v3 (3.1 GB) for the trial. Rumik (7.2 GB) held back per plan.
  Trelis Hinglish Whisper skipped: 6.2 GB and not in MLX format.
- Hinglish test lines in devanagari and roman forms written by hand (no LLM call), reviewed line by line.
- Text normalizer: own Devanagari→Latin mapper with Hindi silent-"a" rules, instead of a library,
  so the folding is controllable.
- Hinglish English share: my natural Hinglish lands at 13-15% English, under the plan's 20-35%
  target. Hard check fails only outside 10-45%; outside 20-35% is a warning. Parth's H4 ratings decide.
- Script hard checks flag turns that look factual (years, UNESCO, "built", superlatives...) but
  list no fact id. This is what catches invented facts without an LLM (calibration script s06).
- Golden set picked (evals/golden_places.yaml): Chokhi Dhani, Amber Fort, Meenakshi Temple,
  Chandni Chowk, Mysore Palace, Humayun's Tomb, Salar Jung Museum, Kaziranga, Fort Kochi, La Boqueria.
- Calibration scripts are short excerpts (80-180 words), not full episodes, so H4 takes ~30 min.
- Round B tags: one delivery tag per line at the start, plus a pause tag after "…", mapped per
  engine (Fish free-form; Maya [excited]/[laughs]/[whispers]/[pause]). Emphasis tags not tested yet.
- Fish reference clips for Hinglish use new lines with a few English words (config/hindi_hosts.yaml
  `hinglish_ref_sample`), so the copied voice has heard English inside Hindi.
- `pipeline/llm.py` default model names (gpt-5.1 / claude-sonnet-5-5) are unverified guesses: set
  LLM_MODEL once a key works.
- TTS model and Whisper are kept loaded together during the bake-off (needed for retry-on-fail).
  Plan said unload voice model before ASR; total stays under ~9 GB, so both fit in 16 GB.

## Claims from A8 checked

- mlx-audio main (0.6.5, commit 3e2368e) includes `maya2`, `fish_qwen3_omni` (Fish S2 Pro) and
  `rumik_oss`. So Rumik **does run on the Mac** (A8 said NVIDIA only) and Fish has an MLX build:
  `mlx-community/fish-audio-s2-pro` (11 GB) and `-8bit` (6.7 GB).
- Maya's Mimi codec loader downloads only the 0.38 GB tokenizer file from the 15.8 GB kyutai repo.
- No Hindi voice for macOS `say` is installed; Indian-English "Aman" is.
- Maya 8-bit on the Mac works. All 20 voice names accepted exactly as on the card. About 1.7x real
  time after warm-up (6 s clip in 10 s); first clip ~86 s (one-off downloads/compile).
- Founding year: most sources say 1990, one says 1989. Test line 4 changed to "Nineteen ninety".
- Founder: business press names Gul Vaswani (not "Gulab Singh Dhoot" / "Goyal").

## Scores

### Listen-back trial (step 1.3), Whisper large-v3-turbo, 22 clips
- Good pairs: min clarity 0.889, mean 0.959. Wrong-text pairs: max 0.34, mean 0.148. Separated: yes.
- Names: 20/20 real names pass at 80; 20/20 swapped names caught.
- Raw: `evals/trial_set/result_whisper-large-v3-turbo.json`.
- First run failed two ways, both fixed: numbers ("1990" vs "Nineteen ninety", now left out of
  clarity) and names (substring match let short names false-pass; now matched against same-length
  word groups with spaces ignored).
- Thresholds kept: clarity 0.85, names 80. large-v3 (3.1 GB) not downloaded: turbo already separates fully.

### Maya voice audition (step 2.3), 19 voices x 3 lines
- All 19 passed 3/3. Mean clarity 0.90-0.96; voice drift across lines 0.06-0.13 (all stable).
- Listen-back cannot rank voices; shortlist by clarity + age fit to hosts (early 30s):
  M Abhay, Shaunak, Siddhant; F Vrinda, Tanushree, Nivedita. Report: output/bakeoff/audition/maya_mlx/summary.md

### Hinglish reference clips for Fish (step 2.4)
- Abhay and Vrinda spoke the new `hinglish_ref_sample` lines, 4 takes each; best by clarity kept
  (0.97 / 0.96, 13.2 s / 11.1 s) -> voices/refs/hinglish/.

### Fish S2 Pro on the Mac (step 2.5)
- Works: mlx-community/fish-audio-s2-pro-8bit, loads in 10 s, ~10x real time (a 5-minute episode
  ~50 minutes). Peak process memory ~3.5 GB plus mapped weights.

### Round A (mixed form, no tags, 12 lines)
| Setup | Passed | Clarity | Tries | Max drift | Pitch range (st) | Words/min | x real time |
|---|---|---|---|---|---|---|---|
| A1 Maya Abhay+Vrinda | 12/12 | 0.957 | 1.08 | 0.166 | 9.4 | 157 | 1.7 |
| A2 Maya Shaunak+Tanushree | 12/12 | 0.959 | 1.08 | 0.151 | 12.3 | 171 | 1.7 |
| A3 Fish, old IndicF5 refs | 12/12 | 0.959 | 1.17 | 0.079 | 11.7 | 183 | 10.3 |
| A4 Fish, new Maya-made refs | 12/12 | 0.945 | 1.00 | 0.135 | 8.4 | 180 | 10.1 |
- Finding: every setup is clear to speech recognition, including the old Hindi refs (A3). So the
  earlier "okayish" Hindi was not an intelligibility problem; it must be accent, naturalness or
  script (bookish translated Hindi). Parth's ears decide at H1.
- Round B took one setup per engine (A1, A4), since listen-back could not separate them.

## Spend estimate (OpenAI)

USD 0.00

## Open questions for Parth

1. The OpenAI key in `.env` is rejected (401 "Incorrect API key"). Code that calls an LLM
   (research.py, writer, judge) cannot run automatically until a working key is added. Until then
   the model running this plan does that work in-session and saves results in the same formats.
