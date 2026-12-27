"""Static checks on the Colab notebook, which needs a T4 and CIFAR-10 and so never runs here.

The notebook imports the model, clustering, fault model, LoRA, INT8 and training code from the
package instead of keeping its own copies. A refactor like that breaks silently: the old outputs stay
in the file, and the first sign of a missing name is a NameError partway through the next
Colab run, after the training cells. These tests read the notebook's code with ``ast``, without
running it, and check that

* it is valid nbformat-4 JSON and every code cell parses once IPython ``!``/``%`` lines are
  removed;
* every ``from vit_lora_jax.<module> import name`` names something that module defines;
* no cell defines its own copy of a function or class that the package has, so the code the
  notebook runs is the code the tests cover;
* run top to bottom, every name a cell reads is a builtin, or is bound by that cell or an
  earlier one;
* the package is installed with ``--no-deps`` before it is imported, so pip cannot replace
  the CUDA JAX that the notebook installed.

The name check over-approximates Python's scoping: a name bound anywhere in a cell, even as a
function's local, counts as bound for the whole cell. So it can miss a misspelling that
happens to match a local, but it never reports a false error for code that runs, and it
catches what a refactor breaks: a call to a definition that was deleted, or a name used
before the cell that defines it.
"""

import ast
import builtins
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).parents[1]
NOTEBOOK = ROOT / "vit_lora_jax.ipynb"
PACKAGE = ROOT / "vit_lora_jax"
BUILTINS = set(dir(builtins))


def strip_magics(source):
    """Blank out IPython shell (``!``) and magic (``%``) lines, keeping line numbers."""
    return "\n".join("" if line.lstrip().startswith(("!", "%")) else line
                     for line in source.split("\n"))


def code_cells(nb):
    """(cell index, parsed code) for every code cell, in notebook order."""
    return [(i, ast.parse(strip_magics("".join(cell["source"])), filename=f"cell {i}"))
            for i, cell in enumerate(nb["cells"]) if cell["cell_type"] == "code"]


def bound_names(tree):
    """Every name the code can bind, in any scope (see the module docstring)."""
    names = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            names.add(node.id)
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.arg):
            names.add(node.arg)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update(a.asname or a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            names.add(node.name)
    return names


def undefined_names(cells):
    """[(cell index, name, line)] for every read of a name not bound by then."""
    known, missing = set(BUILTINS), []
    for i, tree in cells:
        known |= bound_names(tree)
        missing += [(i, n.id, n.lineno) for n in ast.walk(tree)
                    if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                    and n.id not in known]
    return missing


def top_level_defs(tree):
    """Names of the functions and classes defined at the top level of a module or cell."""
    return {n.name for n in tree.body
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))}


def module_names(module):
    """Names a package module binds at its top level (what ``from module import x`` can get)."""
    tree = ast.parse((PACKAGE / f"{module}.py").read_text())
    names = top_level_defs(tree)
    for node in tree.body:
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names |= {n.id for t in targets for n in ast.walk(t) if isinstance(n, ast.Name)}
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names |= {a.asname or a.name.split(".")[0] for a in node.names}
    return names


def package_imports(cells):
    """[(cell index, module, name)] for every ``from vit_lora_jax.<module> import name``."""
    return [(i, node.module.split(".", 1)[1], a.name)
            for i, tree in cells for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and (node.module or "").startswith("vit_lora_jax.")
            for a in node.names]


def inline_copies(cells):
    """[(cell index, name)] for every cell-level def or class the package also defines."""
    package = set().union(*(top_level_defs(ast.parse(p.read_text()))
                            for p in PACKAGE.glob("*.py")))
    package = {n for n in package if not n.startswith("_") and n != "main"}
    return [(i, name) for i, tree in cells for name in sorted(top_level_defs(tree) & package)]


@pytest.fixture(scope="module")
def nb():
    return json.loads(NOTEBOOK.read_text())


@pytest.fixture(scope="module")
def cells(nb):
    return code_cells(nb)


def test_notebook_is_valid_nbformat_4(nb):
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        assert cell["cell_type"] in ("code", "markdown", "raw")
        assert isinstance(cell["source"], list)
        assert all(isinstance(line, str) for line in cell["source"])
        if cell["cell_type"] == "code":
            assert isinstance(cell["outputs"], list)


def test_every_code_cell_parses(cells):
    assert len(cells) > 20          # code_cells raised SyntaxError otherwise


def test_package_imports_exist(cells):
    imports = package_imports(cells)
    assert {m for _, m, _ in imports} >= {"model", "clustering", "faults", "lora", "quant", "train"}
    assert "*" not in {name for _, _, name in imports}
    missing = [(i, m, name) for i, m, name in imports if name not in module_names(m)]
    assert missing == []


def test_no_inline_copies_of_package_code(cells):
    assert inline_copies(cells) == []


def test_notebook_runs_top_to_bottom_without_name_errors(cells):
    assert undefined_names(cells) == []


def test_package_is_installed_without_deps_before_import(nb, cells):
    installs = [i for i, cell in enumerate(nb["cells"]) for line in cell["source"]
                if "pip install" in line and "vit-lora-jax" in line]
    flags = [line for cell in nb["cells"] for line in cell["source"]
             if "pip install" in line and "vit-lora-jax" in line]
    assert installs and all("--no-deps" in line for line in flags)
    first_import = min(i for i, _, _ in package_imports(cells))
    assert min(installs) <= first_import


# The checks above would pass vacuously if the checker were broken, so check the checker.

def cells_of(*sources):
    return code_cells({"cells": [{"cell_type": "code", "source": [s]} for s in sources]})


def test_checker_flags_a_deleted_definition():
    cells = cells_of("from vit_lora_jax.faults import apply_pattern",
                     "levels = apply_pattern(enc, generate_fault_pattern(enc, 0.1, 0))",
                     "enc = {}")
    assert {name for _, name, _ in undefined_names(cells)} == {"enc", "generate_fault_pattern"}


def test_checker_follows_cell_order_and_function_scopes():
    cells = cells_of("!pip install -q something\nimport numpy as np\n%time x = 1",
                     "def f(a, *rest, k=None):\n    global g; g = [a for a in rest]\n"
                     "    return np.sum(a) + later + len(g)\nlater = 2",
                     "print(f(1), g, x)")
    # x is bound only on a %time line, which is blanked out like any other magic
    assert undefined_names(cells) == [(2, "x", 1)]


def test_checker_flags_inline_copies_and_bad_imports():
    cells = cells_of("from vit_lora_jax.clustering import decode, decode_all",
                     "def generate_fault_pattern(encoding, p, seed):\n    pass\n"
                     "def evaluate(model):\n    pass")
    assert inline_copies(cells) == [(1, "generate_fault_pattern")]
    assert [n for _, m, n in package_imports(cells) if n not in module_names(m)] == ["decode_all"]
