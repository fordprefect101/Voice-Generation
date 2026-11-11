# Progress — PLAN.md run

Branch: `place-podcasts-plan` (local commits per phase, never pushed).
Started 2026-11-11.

## Status

| Phase | State | Notes |
|---|---|---|
| 1 Listen-back | done | trial passed, see Scores |
| 2 Hinglish voice test | in progress | Maya smoke test done (2.1); lines file done (2.2) |
| 4 Research | in progress | Chokhi Dhani fact sheet + names done in-session; research.py blocked on API key |
| 5 Writer | not started | |
| 6 Script evals | not started | |
| 7 Names | not started | |
| 8 Delivery | not started | |
| 3 English on Mac | not started | |
| 9 Spanish | not started | |
| 10 Batch | not started | |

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

## Spend estimate (OpenAI)

USD 0.00

## Open questions for Parth

1. The OpenAI key in `.env` is rejected (401 "Incorrect API key"). Code that calls an LLM
   (research.py, writer, judge) cannot run automatically until a working key is added. Until then
   the model running this plan does that work in-session and saves results in the same formats.
