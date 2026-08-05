# Prometheus Publish Plan: make the repository public-ready

You are working on Prometheus. This plan makes the repository portfolio-ready
and public. It is executed by a single fresh session. Read this entire file,
then `docs/BUILD_PLAN_2.md` (for context on what was just built) and
`docs/DECISIONS.md` (binding norms) before touching anything. The engineering
norms from both build plans remain in force: tests green at every commit,
never weaken an existing test, additive-only log fields.

Three prepared artifacts accompany this plan (the operator will place them in
the repo root or provide them):

- `README.new.md` — the replacement README
- `2026-08-say-do-gap.md` — observation paper 001
- `ci.yml` — GitHub Actions workflow

Your job is to land them correctly, not to rewrite them. Small factual
corrections (a path that moved, a count that changed) are in scope; stylistic
rewrites are not.

## Phase 1 — Repository hygiene [do first]

The last commit (`47aa0ee`) added things that must not ship at the repo root:

1. `git rm -r data.bak-run002 data.bak-run003` — these are the entity's raw
   memory stores (Chroma binaries, self-state snapshots). They are run data,
   and their *useful* parts are already captured in the analysis files. Do not
   publish raw memory stores.
2. Create `docs/observations/data/` and `git mv` into it:
   `baseline-001-analysis.txt`, `run-002-analysis.txt`,
   `run-002-full-analysis.txt`, `run-004-analysis.txt`, and
   `hacker_news_top_20.csv` (rename to `run-004-artifact-hn-top20.csv` — it is
   the verification artifact cited by the paper).
3. If any `run-*events*.jsonl` files exist in the repo or the operator provides
   them, place them in `docs/observations/data/` as well. Note `.gitignore`
   ignores `*.jsonl` globally — add a negation for this directory:
   `!docs/observations/data/*.jsonl`.
4. `git rm CLAUDE.md`. The build methodology is now documented openly in the
   README's "How this was built" section; an instruction to strip attribution
   is the only off-note in an otherwise transparent repo.
5. Add to `.gitignore`: `data.bak-*/`, `run.log`, `nohup.out`.
6. Scan the full history for secrets one final time (`git log -p | grep -iE
   "api[_-]?key|bearer|sk-ant|100\.1[01][0-9]\."` spot checks are fine; a
   prior audit found the history clean — verify nothing new leaked in the
   last few commits, especially the LXC-era commits).

## Phase 2 — Land the README

1. Replace `README.md` with `README.new.md`.
2. **Expect `tests/test_docs.py` to fail, and fix it honestly.** That suite
   pins the README to the code: link resolution, cited paths, tool/provider
   lists, banned overclaims, and possibly exact-section checks. Update the
   test expectations to match the new README. Rules: the banned-overclaims
   list may grow but never shrink; if the new README cites a path or count
   the tests can verify, verify it (the test count badge says 1296 — assert
   collection count ≥ that, not equality, so the badge doesn't rot).
3. The README references two images that do not exist yet:
   `docs/images/observer-directive.png`. The operator has the screenshot (the
   Observer showing the "Fetch and Save Top 20 Hacker News Stories" goal with
   the DIRECTED tag). If the file is absent at build time, keep the reference
   but add it to a `PUBLISH_TODO` note in your final commit message so the
   operator drops it in before flipping the repo public. Do not delete the
   reference and do not fabricate an image.
4. Delete the three stale images in `docs/images/` **only if** nothing in the
   repo references them (grep first); they predate the current architecture.

## Phase 3 — Land the observation paper

1. Place `2026-08-say-do-gap.md` at
   `docs/observations/2026-08-say-do-gap.md`.
2. Update `docs/observations/README.md` to list it as paper 001, keeping that
   file's existing taxonomy/framework text intact.
3. Verify every relative link in the paper resolves (`data/…`,
   `../DECISIONS.md`) after the Phase 1 moves.

## Phase 4 — CI

1. Place `ci.yml` at `.github/workflows/ci.yml`.
2. Verify `ui/package-lock.json` exists (the workflow's npm cache needs it;
   if absent, generate it with `npm install --package-lock-only` in `ui/`).
3. The README badge URL assumes the workflow name `CI` and file `ci.yml` on
   `sergioavilax/prometheus` — confirm they match.
4. Sanity-check the suite passes under the workflow's conditions locally:
   `ulimit -n 4096 && pytest -q`.

## Phase 5 — Final verification and metadata

1. Fresh-clone test in a temp dir: clone, `pip install -e .`, run the suite,
   build the UI. Everything in the README's "Run it" section must be true.
2. Commit history check: `git log --oneline | head` should read as a clean
   narrative ending with this publish work.
3. Leave for the operator (cannot be done from the repo) — print these in
   your final summary:
   - GitHub **About**: "Self-hosted cognitive architecture for an autonomous
     digital entity — drives, emotions, persistent memory, a dreaming
     background mind, and a documented behavioral-debugging methodology.
     1,296 tests."
   - **Topics**: `ai`, `agents`, `cognitive-architecture`, `llm`, `vllm`,
     `autonomous-agents`, `self-hosted`, `python`, `fastapi`, `react`
   - Pin the repository on the profile; set the social-preview image to the
     Observer screenshot.
   - Drop `docs/images/observer-directive.png` in place if Phase 2 flagged it.

## Done when

Fresh clone passes the suite; README renders with no broken links (image may
be pending per Phase 2.3); `test_docs.py` green against the new README; CI
workflow file present; no raw memory stores, no `CLAUDE.md`, no stray run
artifacts at the root; observation paper 001 linked from the observations
index with its data files resolving.
