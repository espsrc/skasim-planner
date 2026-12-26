# Publishing the Documentation

This documentation site is built with **[Zensical](https://zensical.org/)** (the official successor to Material for MkDocs, reading [`mkdocs.yml`](https://github.com/espsrc/skasim-planner/blob/main/mkdocs.yml) directly with MathJax 3 via `pymdownx.arithmatex`) and deployed automatically to **GitHub Pages** via [`.github/workflows/docs.yml`](https://github.com/espsrc/skasim-planner/blob/main/.github/workflows/docs.yml).

---

## Building and previewing locally

Documentation dependencies are kept separate from runtime dependencies (defined in `docs/requirements.txt` and the optional `[docs]` extra in `pyproject.toml`). Install them into a dedicated virtual environment:

```bash
python3 -m venv .docs-venv
.docs-venv/bin/pip install -r docs/requirements.txt
# or: .docs-venv/bin/pip install -e ".[docs]"
```

Preview locally with live reload at `http://127.0.0.1:8000`:

```bash
.docs-venv/bin/zensical serve -f mkdocs.yml
```

Verify a clean production build (matching CI):

```bash
.docs-venv/bin/zensical build -f mkdocs.yml --clean --strict
```

The built static site is written to `site/` (git-ignored).

---

## One-time GitHub Pages setup (repository admin)

The `.github/workflows/docs.yml` workflow builds the site with `zensical build -f mkdocs.yml --clean --strict` and deploys it using the official `actions/upload-pages-artifact` and `actions/deploy-pages` actions whenever `main` receives commits touching `docs/**`, `mkdocs.yml`, or `.github/workflows/docs.yml` (or when triggered manually via **Actions → Docs → Run workflow**).

Before the first deployment succeeds, a repository administrator must enable GitHub Pages from Actions once:

1. Open **Settings → Pages** in `espsrc/skasim-planner` on GitHub.
2. Under **Build and deployment → Source**, select **GitHub Actions** (not *Deploy from a branch*).
3. Push to `main` or trigger **Actions → Docs → Run workflow** manually.

The published site will then be live at **`https://espsrc.github.io/skasim-planner/`**.

---

## Regenerating UI screenshots

Overview screenshots under `docs/assets/screenshots/` and annotated region/comparison figures under `docs/assets/screenshots/annotated/` can be regenerated reproducibly with Playwright and system Google Chrome:

```bash
.docs-venv/bin/pip install playwright pillow

# Annotated regions and side-by-side comparisons (docs/assets/screenshots/annotated/)
.docs-venv/bin/python scripts/docs_annotated_screenshots.py \
  --port 8789 \
  --server-python .venv/bin/python

# Full-window overview screenshots (01-overview-light.webp, 02-overview-dark.webp)
.docs-venv/bin/python scripts/docs_screenshots.py \
  --port 8785 \
  --server-python .venv/bin/python
```
