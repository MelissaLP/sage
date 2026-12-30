# Coding preferences

I want to understand and maintain every line of code you write. Readability beats cleverness.

## Style
- Follow PEP 8. Run `ruff check --line-length 120` after editing Python files (SAGE has no ruff config yet).
- Use descriptive names (`snr_threshold`, not `thr`). No single-letter names except loop indices.
- Add type hints to function signatures.
- Write NumPy-style docstrings for public functions and classes.

## Simplicity
- Prefer the simplest solution that works. No premature abstraction, no extra classes or
  design patterns unless they solve a real problem now.
- Keep functions short and doing one thing (aim for under ~40 lines).
- Avoid deep nesting; use early returns.
- No clever one-liners, nested comprehensions or chained lambdas when a plain loop is clearer.
- Don't add dependencies without asking me first.
- Reuse existing code in the repo before writing new helpers.

## Comments
- Comment the *why*, not the *what*.
- Explain non-obvious physics/maths choices (units, conventions, normalisations).

## Explanations
- Explain as to a physics student, with mathematical rigour: define every symbol, state the assumptions, derive the
  result, and say what is exact, approximate or untested.
- Put the full mathematical description (definitions, assumptions, derivation) before the results, in notes and
  in replies, with the detail suitable for a physics bachelor.
- Use the notation of the paper a method comes from (e.g. Omicron: Robinet et al. 2020), and say where ours differs.

## Workflow
- Before a big change, briefly outline the plan and wait for my OK.
- After making changes, give me a short summary: what changed, where, and why.
- Make small, focused changes rather than rewriting whole files.
- Flag every removal before making it: a deleted file, or code taken out of a file (a function, a block, a fallback). Say what goes and why, and show it; never hide a removal inside a larger edit.
- If something is ambiguous, ask instead of guessing.
- When something that used to work breaks, first diff the current code against the last version written by me or my
  collaborators, not by Claude (an earlier commit, the original repo or a file I point to; `git log` shows the
  authors), and read what changed; only then run tests or experiments. Claude's own intermediate versions are not the
  reference: they may carry the bug.

## This folder
- `eucaif/` holds the EUCAIF studies built on SAGE (datasets, benchmarks, the Omicron calibration). Work directly on
  the `eucaif` branch.
- SAGE's style: 120 columns, double quotes, `dict(...)` calls (so ruff's C408 is expected). Leave existing lint
  findings alone, and don't run `ruff format` on files you didn't write.
- Python 3.9+ (`pyproject.toml`): nothing that needs a newer version, e.g. `match` or `X | Y` in annotations evaluated at
  run time.
- Don't change SAGE's data during trencadis's phase 1: new corrections (e.g. `omicron_ratio`) stay opt-in.
- Figures for the docs go in `docs/_static/`; `.png` is git-ignored there, so add them with `git add -f`.
