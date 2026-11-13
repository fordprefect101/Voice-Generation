# Progress — PLAN.md run

Branch: `place-podcasts-plan` (local commits per phase, never pushed).
Started 2026-11-11.

## Status

| Phase | State | Notes |
|---|---|---|
| 1 Listen-back | done | trial passed, see Scores |
| 2 Hinglish voice test | waiting on Parth (H1+H3) | Rounds A, B, C done; review pages built; ADR-002 drafted |
| 4 Research | in progress | Chokhi Dhani + Amber Fort fact sheets and names done in-session; golden set chosen; research.py written, blocked on API key |
| 5 Writer | in progress | angle/writer/critic code written (blocked on key); Hinglish Chokhi Dhani script written in-session, passes hard checks |
| 6 Script evals | in progress | hard checks + judge + calibration code; 12 calibration scripts + H4 rating page built |
| 7 Names | in progress | per-language lists; Chokhi Dhani Hinglish 23/23 names pass (Maya Abhay); English 'dhol' fails on Fish |
| 8 Delivery | in progress | delivery_metrics.py + drift; tag effect measured (step 8.2); limits wait for ratings |
| 3 English on Mac | waiting on Parth (H5) | Fish and Maya English episodes made on the Mac |
| 9 Spanish | waiting on Parth | style + 12 lines + names; 3 male / 5 female Fish-designed voices to pick |
| 10 Batch | in progress | run_episode (with cost.json), run_batch, run_regression, README written |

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

### Round B (written form, tags; lines 1,4,6,12 / 1,5,8,11)
Scored against one common reference (the mixed text), since each form's own spelling biases the tool:
| | mixed | roman | devanagari |
|---|---|---|---|
| Maya (A1/B1/B2) | 0.942 | 0.898 | 0.904 |
| Fish (A4/B4/B5) | 0.903 | 0.886 | 0.915 |
- Tags are not read aloud. Clarity slightly lower with tags (Maya 0.953 -> 0.925, Fish 0.947 -> 0.915), one take each.
- Delivery (step 8.2): Maya tags change delivery measurably ([excited] pitch movement 0.66 -> 0.90;
  [whispers] pitch range 10.9 -> 7.7 st, slower). Fish effect smaller except the chuckle line.

### Round C: full episodes (same Hinglish script; English = existing Fish-directed script)
| Run | Turns passed | Clarity | Tries | Generation | Length |
|---|---|---|---|---|---|
| Hinglish, Maya A1 | 34/34 | 0.943 | 1.03 | 6 min | 4.4 min |
| Hinglish, Fish A4 | 34/34 | 0.932 | 1.18 | 54 min | 4.2 min |
| English, Fish on Mac | 43/44 | 0.996 | 1.07 | 60 min | 3.8 min |
| English, Maya Siddhant+Vaidehi | 44/44 | 0.994 | 1.05 | 6 min | 4.3 min |
- English Fish turn 8: "dhol" (respelled "dhohl") heard as "dull" on all 3 tries. Maya passed it.
- Listen-back false fail found and fixed: "hundred percent" vs Whisper "100%". "%" now folds to
  "percent". Trial re-run: unchanged (separated, 20/20 names). All episode reports re-scored.
- The only rented-machine English audio in the repo is a 45 s sample (episode.wav, Aug 2026); no full
  rented-machine episode exists to compare against. It is on the review page as "English episode Z".

### Spanish voices (step 9.3)
- Fish invents a voice per seed with no reference. Female line: 5/6 female-pitched. Male line: 1/6
  male-pitched on the first pass; after adding "encantado" and a "[a warm adult male voice]" tag, 2/8 more.
  Candidates for Parth: male seeds 103, 200, 206; female 101-105. All clarity >= 0.94.

### Name check (Phase 7)
- Chokhi Dhani Hinglish, Maya Abhay: 23/23 names pass listen-back on the first spelling.

### Automatic research and writing (key working, 2026-11-12)
- Model: gpt-5.5 (account also has gpt-5.6-*, gpt-6-*, gpt-6.1-*; prices unchecked).
- research.py on Meenakshi Temple: 42 facts (34 high, 8 medium) in 3 min, but dry (12 practical incl.
  address, 2 surprises). Prompt rewritten to require stories/surprises/senses and cap practical; not re-run.
- Writer on Chokhi Dhani Hinglish (run 2026-11-12-hing-auto): passes hard checks, 727 words, English
  share 11% (warning). Judge 3.57/5 - exactly the same as the hand-written script, so the judge does not
  separate them yet; calibration (H4) is needed before trusting it.

### Expressiveness (Parth 2026-11-13: both Hinglish episodes "fail in expressiveness"; plan approved)
- Cause found: in Round C every expressiveness lever was off - no tags (setups had tags: false and the
  direct stage stripped them), references picked for clarity only, default (cautious) sampling.
- Average pitch range per turn (semitones), first 14 turns: Hinglish Fish 7.6, Hinglish Maya 10.0,
  English Fish 10.7 (kept its tags), English Maya 13.0.
- Picking voices by clarity picked the flattest ones: of 9 female Maya voices Vrinda is the least
  lively (pitch range 8.5); Abhay is 8th of 10 males. Liveliest adults: Vaidehi (14.5), Anirban (13.9).
- New: pipeline/hinglish_director.py tags each line (emotion, intensity, [emphasis], pauses) without
  changing words; 12/12 test lines directed with no fallback. Mapped per engine (Fish free-form tags,
  Maya [excited]/[laughs]/[whispers]/[pause], Rumik description + <laugh>/<chuckle>).
- Lively Fish references (voices/refs/hinglish_lively/, picked by pitch movement among clear takes):
  Anirban 16.6 st (old Abhay ref 10.9), Vaidehi 15.9 st (old Vrinda ref 9.1).
- Rumik OSS-1 downloaded (7.2 GB); total new downloads now ~18.8 GB of the 20 GB budget.
- Round D (lines 1, 2, 5, 6, 8, 11), all clips pass listen-back:
| Setup | Clips | Pitch range | Pitch move | Loud range | x real time |
|---|---|---|---|---|---|
| A1 Maya Abhay/Vrinda, no tags (baseline) | 6 | 9.8 | 0.54 | 20.8 | 1.7 |
| A4 Fish clarity refs, no tags (baseline) | 6 | 8.0 | 0.52 | 20.0 | 10.4 |
| D1 Fish lively refs + director tags + temp 0.9 | 6 | 11.8 | 0.74 | 21.0 | 14.1 |
| D2 Maya Anirban/Vaidehi + director tags | 6 | 10.3 | 0.66 | 20.7 | 1.7 |
| D3 Rumik Ira (female lines) | 3 | 11.9 | 0.69 | 23.5 | 16.9 |
| D4 Rumik Siya (female lines) | 3 | 8.5 | 0.60 | 24.2 | 19.7 |
| D5 Maya Anirban/Vaidehi, no tags | 6 | 14.2 | 0.74 | 18.9 | 1.7 |
- Tags HURT Maya here: same voices and lines, untagged vs tagged pitch range 16.7->15.7, 11.8->10.6,
  16.4->11.5, 12.0->9.9, 15.2->7.8 ([laughs]); line 11 with [whispers] 6.2. Maya now gets plain text
  (pipeline/hinglish_director.py). The voice swap (Abhay/Vrinda -> Anirban/Vaidehi) did the work.
  This partly contradicts Round B ([excited] raised Abhay's pitch movement); all single takes.
- D1 changes four things at once vs A4 (voices, references, tags, temperature); no single lever is
  credited. Fish got slower (14x real time).
- Not yet wired: run_episode.py does not call the director, so full episodes are still made flat.
  [warm] and [playful] Fish tags were not exercised in Round D; check they are not read aloud.
- Measurement only; Parth judges on output/blind/h2_expressive/index.html (30 clips, blind).
- Rumik on the Mac: ~1.5-2.5 min per clip (17-20x real time); female voices only.

## Spend estimate (OpenAI)

USD 1.21 (output/llm_spend.json; high fallback prices)

## Open questions for Parth

0. The listening session: output/blind/review/index.html (links to the clip page and script page).
0b. Expressiveness page (do this FIRST; 36 clips): output/blind/h2_expressive/index.html. The h1 Hinglish
    clip page compares voices since moved away from; script ratings, episodes and Spanish picks still stand. Also wanted: the
    Gemini audio Parth likes, as the measurable target.

1. RESOLVED 2026-11-12: the key in `.env` is valid. `~/.zshrc` exports an older OPENAI_API_KEY
   (84 chars, not "sk-") that overrode it. pipeline/llm.py and director_common.py now let `.env` win.
   ~/.zshrc was not changed; Parth may want to remove that old line.
2. Budget: automatic research costs ~0.59 USD per place and writing ~0.54 per script (estimates at a
   deliberately high fallback price). Finishing the golden set (7 more places + scripts) would pass
   the 5 USD limit. Needs Parth's yes on a higher limit.
