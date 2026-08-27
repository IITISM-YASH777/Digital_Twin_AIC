"""THE IMPORTANT TEST.

The whole evaluation rests on one claim: the twin never sees the plant's hidden
state. If any module of the product could reach into `twin.plant`, every metric
in docs/RESULTS.md would be self-graded and worthless.

Rather than promise that in prose, this test proves it mechanically. It parses
the abstract syntax tree of every Python module that ships as part of the
product and fails if any of them reaches for the ground-truth simulator -- by
import, by relative import, by importlib string, or by reading one of the
plant's own artefact files.

Two allow-listed exceptions, both of which are tooling rather than product:
  * src/twin/plant/**            -- is the ground truth
  * scripts/generate_dataset.py  -- runs the plant to produce the dataset
  * scripts/gen_configs.py       -- writes the engineering config
"""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "twin"
SCRIPTS = ROOT / "scripts"

ALLOWED = {
    SRC / "plant",
    SCRIPTS / "generate_dataset.py",
    SCRIPTS / "gen_configs.py",
}

# Ground-truth artefacts the PREDICTION PATH must never open. The telemetry
# parquet is fair game; these are not.
#
# The evaluation harness is the one place that must read them -- you cannot
# score a forecast without the outcome -- so src/twin/eval and scripts/evaluate
# are exempt from this particular check. They are NOT exempt from the import
# ban: even the scorer reaches ground truth through published artefacts rather
# than by importing the simulator that produced them.
FORBIDDEN_ARTEFACTS = ("truth_quality", "truth_defects", "truth_vehicles")

SCORING_PATHS = {
    SRC / "eval",
    SCRIPTS / "evaluate.py",
}


def _may_read_truth(path: Path) -> bool:
    return any(path == a or a in path.parents for a in SCORING_PATHS)


def _is_allowed(path: Path) -> bool:
    return any(path == a or a in path.parents for a in ALLOWED)


def product_modules() -> list[Path]:
    out = []
    for base in (SRC, SCRIPTS):
        for p in sorted(base.rglob("*.py")):
            if not _is_allowed(p):
                out.append(p)
    return out


def _import_targets(tree: ast.AST, path: Path):
    """Yield (lineno, dotted_name) for every import in the module."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            # `from ..plant.world import X` arrives as module='plant.world', level=2
            base = node.module or ""
            yield node.lineno, ("." * node.level) + base
            for alias in node.names:
                yield node.lineno, (("." * node.level) + base + "." + alias.name).strip(".")


def _docstring_nodes(tree: ast.AST) -> set:
    """Ids of Constant nodes that are docstrings.

    Docstrings are prose about the code, and this file's own module docstring
    happily discusses `twin.plant`. Only executable string literals can smuggle
    an import past the AST check, so those are what the scan looks at.
    """
    out = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef,
                             ast.AsyncFunctionDef)):
            body = getattr(node, "body", None)
            if (body and isinstance(body[0], ast.Expr)
                    and isinstance(body[0].value, ast.Constant)
                    and isinstance(body[0].value.value, str)):
                out.add(id(body[0].value))
    return out


def _string_constants(tree: ast.AST):
    skip = _docstring_nodes(tree)
    for node in ast.walk(tree):
        if (isinstance(node, ast.Constant) and isinstance(node.value, str)
                and id(node) not in skip):
            yield node.lineno, node.value


def test_the_scan_covers_every_product_module():
    """Guards against the test passing vacuously.

    The failure mode worth catching is an over-broad allow-list -- someone adds
    `src/twin` to ALLOWED and every assertion below quietly stops running. So
    rather than assert a module count, assert the identity: every Python file
    under src/twin that is not part of the ground-truth simulator MUST be in
    the scan. That holds at any stage of the build.
    """
    scanned = set(product_modules())
    expected = {p for p in SRC.rglob("*.py")
                if (SRC / "plant") not in p.parents}
    missing = expected - scanned
    assert not missing, (
        "these product modules are not being scanned by the isolation test: "
        + ", ".join(sorted(str(p.relative_to(ROOT)) for p in missing))
    )
    assert (SRC / "kernel" / "pressure.py") in scanned, \
        "the twin kernel itself is not being scanned"


@pytest.mark.parametrize("path", product_modules(), ids=lambda p: str(p.relative_to(ROOT)))
def test_no_module_imports_the_plant(path: Path):
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    rel = path.relative_to(ROOT)

    for lineno, name in _import_targets(tree, path):
        parts = name.lstrip(".").split(".")
        assert "plant" not in parts, (
            f"ISOLATION BREACH: {rel}:{lineno} imports {name!r}.\n"
            "The twin kernel must consume emitted telemetry only. If you need a "
            "value the plant has, either emit it as telemetry or estimate it."
        )

    for lineno, text in _string_constants(tree):
        assert "twin.plant" not in text, (
            f"ISOLATION BREACH: {rel}:{lineno} references {text!r} as a string, "
            "which would let importlib bypass the AST check."
        )
        if _may_read_truth(path):
            continue
        for bad in FORBIDDEN_ARTEFACTS:
            assert bad not in text, (
                f"ISOLATION BREACH: {rel}:{lineno} opens ground-truth artefact "
                f"{text!r}. Only the evaluation harness may read truth, and it "
                "does so through eval/, never through the prediction path."
            )


def test_plant_package_is_self_contained():
    """The plant may import shared config and the pressure definition, but it
    must not depend on the product's risk model -- otherwise ground truth would
    be contaminated by the thing being graded."""
    forbidden = {"risk", "rank", "trace", "eval", "api", "narrate", "scenario"}
    for path in sorted((SRC / "plant").rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for lineno, name in _import_targets(tree, path):
            parts = set(name.lstrip(".").split("."))
            hit = parts & forbidden
            assert not hit, (
                f"REVERSE BREACH: {path.relative_to(ROOT)}:{lineno} imports "
                f"{name!r}. The ground-truth simulator must not depend on the "
                "product's modelling code."
            )
