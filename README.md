# מד״ר — עוזר למידה

Study assistant for ordinary differential equations: classifies an ODE, solves it step by step with every
method from the course that fits, plots it, and generates practice questions. The GUI is in Hebrew (RTL).

## Run

```bash
uv sync
cd src
uv run streamlit run gui.py      # GUI (or: uv run python gui.py)
uv run python app.py             # command-line version (English)
```

Or with Docker: `docker build -t ode-solver . && docker run -p 8501:8501 ode-solver`, then open http://localhost:8501.

## Test

```bash
uv run pytest src/tests
```

## Layout

```
src/
  gui.py        # Streamlit entry point: navigation + RTL styling
  views/        # one page each: home, solve & plot, practice, syntax
  ui/           # Hebrew texts, LaTeX helpers, Plotly charts
  assistant/    # parser, classifier, solver, practice questions (UI-free)
  methods/      # the solution methods themselves
  app.py        # CLI
```

Input syntax: `y'' + 9y = 6tan(3x)`, `y' = 2x(1 + y^2)`, `x^2`, `2x`, `e^x`, `sin`, `ln`, `sqrt`, `pi`.
