# archbench results (built site)

This `gh-pages` branch holds the built results page for archbench, a benchmark where AI models design a house from a client's brief, a site survey and local rules, and a deterministic grader reviews the design as a building permit would.

Live page: https://felixyifeiwang.github.io/archbench/
Source (grader, tasks, harness, page): the `main` branch.

Static site: `index.html` reads `data/results.json`, the render packs `data/img-*.json` and the 3D models in `data/glb/`. Built with `python3 web2/build_gh.py web2 <out>` from `main`. Provisional results; see the Method section on the page.
