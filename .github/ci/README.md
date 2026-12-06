# CI checks

`ci.yml` runs on pushes and pull requests and can be called by the Pages workflow. Its Ubuntu matrix runs Python 3.10 and 3.12. The 3.12 lane installs the pinned PyTorch CPU wheel to exercise the training tests. Coverage artifacts report Python branches reached in the test process. The C++17 smoke test independently checks the CPU reference. Native CUDA parity requires the local opt-in procedure in the project benchmark documentation.

The evidence job validates archived captures and regenerates all five checked-in pages for an exact comparison. Ruff checks Python syntax and undefined names across the project. Formatting and strict mypy cover the Pages staging helper and its tests. The Playwright job runs Chromium over local files and compares 60 viewport/state/preference combinations against the immutable, audited revision in `visual-reference.txt`. Both sides run on the same browser and host. Automated axe violations, document overflow greater than 1px and screenshots with more than 0.1% changed pixels fail the job. An intentional visual change needs a reviewed audit of the changed states and a follow-up update to the reference revision.

Run the checks from the repository root. The capture regeneration command writes the five generated HTML files.

```sh
python -m pip install -r .github/ci/requirements.txt
mkdir -p build
export COVERAGE_FILE=build/.coverage
RMSNORM_RUN_CUDA_TESTS=0 python -m coverage run --branch \
  --source=app,production,showcase,windows -m unittest discover -s tests -v
python -m coverage report --show-missing
bash .github/ci/check-evidence.sh
c++ -std=c++17 -Wall -Wextra -Werror tests/cpu_smoke.cpp -o build/cpu-smoke
build/cpu-smoke

npm ci --prefix .github/ci --ignore-scripts --no-audit --no-fund
.github/ci/node_modules/.bin/playwright install chromium
reference=$(mktemp -d)
git archive "$(cat .github/ci/visual-reference.txt)" showcase | tar -x -C "$reference"
node .github/ci/check-showcase.mjs "$reference" build/visual
node tests/showcase_interaction.cjs

python -B -m unittest discover -s .github/ci -p 'test_stage_pages.py' -v
python -B .github/ci/stage_pages.py build/pages
```

Set `CHROMIUM_EXECUTABLE` to an installed Chrome binary to run the visual gate locally with that browser. Open `build/pages/index.html` to inspect the staged Pages artifact.

Publishing requires a manual workflow dispatch on the default branch with the **Publish** checkbox selected and the repository Pages source set to GitHub Actions. All CI jobs must pass first. The `github-pages` environment can enforce required reviewers where the repository supports them. The staging allowlist includes the showcase and evidence linked directly from its HTML pages.
