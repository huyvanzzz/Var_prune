import json
from pathlib import Path

NOTEBOOK = Path(__file__).parent.parent / "kaggle" / "hart_studio.ipynb"


def test_notebook_pulls_repo_then_runs_probe():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    code = ["".join(c["source"]) for c in nb["cells"] if c["cell_type"] == "code"]
    for cell in code:  # shell lines are IPython syntax, the rest must be valid Python
        compile("\n".join("pass" if l.startswith("!") else l for l in cell.splitlines()), "cell", "exec")
    text = "\n".join(code)
    assert text.index("REPO_URL =") < text.index('"clone"') < text.index("kaggle/kaggle_probe.py")
    assert nb["metadata"]["kernelspec"]["name"] == "python3"


def test_notebook_points_at_the_real_repo_and_an_existing_probe():
    text = NOTEBOOK.read_text(encoding="utf-8")
    assert "https://github.com/huyvanzzz/Var_prune.git" in text
    assert "{CODE}/hart-var-studio/kaggle/kaggle_probe.py" in text
    assert (NOTEBOOK.parent / "kaggle_probe.py").exists()
