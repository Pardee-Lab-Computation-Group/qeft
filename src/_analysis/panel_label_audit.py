"""
Audit the panel letters of every publication figure against the caption spec.

`EXPECTED` maps each publication stem to the panel letters its caption
specifies. A stem whose caption describes no panels is listed with an empty
tuple, because its facets are identified by their own titles. Where one
captioned panel spans several axes the panel takes a single letter, so the
letter count does not equal the axis count.

`audit_panel_labels` in `msa_ablation.py` runs the same check for one stem;
this module runs it for every stem in a collection's publication directory.

Subroutines
-----------
`EXPECTED`     Stem -> the panel letters that figure must draw, empty tuple for
               the unlettered ones. This IS the caption spec; edit it when a
               caption changes, not when a figure changes.
`letters_in`   The bold single lowercase letters drawn in one exported SVG, in
               the order they appear.
`audit_dir`    Audit every `*.svg` in a publication directory against
               `EXPECTED`. Returns (ok, problems).
`main`         CLI. Exits non-zero if anything disagrees, so it can gate a
               release the way `figure_publication.main()` gates a render.

Non-obvious implementation details
----------------------------------
* Reads the exported SVG, not the plotting source: a label the code intends to
  draw but which a layout change drops is visible only in the export.
* Works only because the publication style sets `svg.fonttype: none`, keeping
  text as text rather than converting it to paths.
* Matches the weight on the `<text>` element itself, which is where matplotlib
  puts `fontweight="bold"`; a weight inherited from an enclosing group would be
  missed. Shared with `msa_ablation._SVG_TEXT_RE` / `_BOLD_RE` by construction.
* A stem on disk that is absent from `EXPECTED` is a problem, not a skip --
  otherwise a new figure escapes the audit entirely.

Examples
--------
    # Audit the published figures (the normal invocation)
    python3 -m _analysis.panel_label_audit            # from src/

    # Audit another collection's publication dir
    python3 -m _analysis.panel_label_audit --collection .
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

#: Panel letters each publication figure must draw, per its caption.
#: An empty tuple means "deliberately unlettered" -- see the module docstring.
EXPECTED: dict[str, tuple[str, ...]] = {
    # ---- lettered ----------------------------------------------------------
    "energy_throughput_by_batch_size": ("a", "b"),
    "ft_compute_lora_decomposition": ("a", "b", "c", "d"),
    "ft_perf_topk": ("a", "b"),
    "ft_rep_base_cka_combined": ("a", "b"),
    "ft_rep_cka_combined": ("a", "b"),
    "ft_rep_full_qlora_full_contrast_combined": ("a", "b"),
    "ft_rep_probe_base_qlora_4panel_combined": ("a", "b"),
    "memory_speed_percent_diff_heatmap": ("a", "b"),
    "power_energy_percent_diff_heatmap": ("a", "b"),
    "pub_arm_decomposition": ("a", "b"),
    "uncon_characteristics_msa_ablation": ("a", "b"),
    "uncon_characteristics_msa_depth": ("a", "b"),
    "uncon_kl_div_combined": ("a", "b", "c"),
    "uncon_kl_div_length_combined": ("a", "b", "c"),

    # ---- deliberately unlettered: the caption describes no panels ----------
    "ft_perf_heatmap": (),               # Fig. 2  — one heatmap + colourbar
    "ft_perf_model_size_esm2": (),       # Fig. 3  — faceted, titled facets
    "uncon_characteristics_profile": (),  # Fig. 6  — single axis
    "uncon_compute_heatmap": (),         # Fig. 10 — one heatmap + colourbar
    "ft_perf_barplots": (),              # S1      — six task facets
    "uncon_characteristics_length_and_ss": (),   # S4 — 32 facets

    # ---- Fig. 7 components, not placed as figures in their own right -------
    "uncon_kl_div_kl_vs_entropy": (),
    "uncon_kl_div_kl_vs_entropy_hexbin_shared": (),   # reaches the paper as 7c
    "uncon_kl_div_kl_vs_position": (),
}

_SVG_TEXT_RE = re.compile(r"<text([^>]*)>([^<]*)</text>")
_BOLD_RE = re.compile(r"font-weight:\s*(bold|[6-9]00)")


def letters_in(svg_path: Path) -> tuple[str, ...]:
    """Bold single lowercase letters drawn in one exported SVG, in order."""
    svg = svg_path.read_text()
    return tuple(body.strip() for style, body in _SVG_TEXT_RE.findall(svg)
                 if _BOLD_RE.search(style)
                 and len(body.strip()) == 1 and body.strip().isalpha()
                 and body.strip().islower())


def audit_dir(pub_dir: Path) -> tuple[int, list[str]]:
    """Audit every SVG in `pub_dir`. Returns (n_ok, problem descriptions)."""
    problems: list[str] = []
    ok = 0
    stems = sorted(p.stem for p in pub_dir.glob("*.svg"))
    for stem in stems:
        found = letters_in(pub_dir / f"{stem}.svg")
        if stem not in EXPECTED:
            problems.append(
                f"{stem}: not in EXPECTED — a new figure must declare its "
                f"caption spec (it draws {', '.join(found) or 'no letters'})")
            continue
        want = EXPECTED[stem]
        if found == want:
            ok += 1
        else:
            problems.append(
                f"{stem}: caption specifies {', '.join(want) or '(none)'}, "
                f"figure draws {', '.join(found) or '(none)'}")
    for stem in EXPECTED:
        if not (pub_dir / f"{stem}.svg").exists():
            problems.append(f"{stem}: declared in EXPECTED but not on disk")
    return ok, problems


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--collection", default=".")
    args = p.parse_args()

    from _constants.paths import collection_root  # local: keeps import cost off callers

    pub_dir = collection_root(args.collection) / "figures" / "publication"
    if not pub_dir.is_dir():
        print(f"[panel-labels] no publication dir at {pub_dir}")
        sys.exit(1)

    ok, problems = audit_dir(pub_dir)
    total = ok + len(problems)
    print(f"[panel-labels] {pub_dir}")
    print(f"[panel-labels] {ok} of {total} figures match their caption spec "
          f"({sum(1 for v in EXPECTED.values() if v)} lettered, "
          f"{sum(1 for v in EXPECTED.values() if not v)} deliberately unlettered)")
    for prob in problems:
        print(f"[panel-labels MISMATCH] {prob}")
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
