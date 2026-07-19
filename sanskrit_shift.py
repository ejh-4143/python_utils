"""
sankey_shift: visualize how a categorical feature shifts between two columns.

Purpose
-------
Given two columns of the same DataFrame that hold the "before" and "after"
value of the same categorical feature (e.g. `status_2023` -> `status_2024`,
or `first_touch_channel` -> `last_touch_channel`), this module draws a
two-column Sankey diagram: categories from the old column on the left,
categories from the new column on the right, with flows sized by row count.

Usage
-----
    from sankey_shift import plot_category_shift_sankey

    fig = plot_category_shift_sankey(df, old_col="tier_q1", new_col="tier_q2")
    fig.show()

Requires `plotly` (not otherwise a dependency of this repo).

Design choices
--------------
- **Same category order on both sides**: categories are ranked once - by
  descending count in `old_col`, with any category that only appears in
  `new_col` appended afterward (ranked by its own count) - and that single
  order is used for vertical position on *both* sides. This makes it easy to
  visually trace a category straight across when little has changed, and any
  diagonal flow immediately reads as movement.
- **Fixed node layout, not Plotly's default auto-arrangement**: Plotly's
  Sankey normally reorders nodes to minimize crossings, which would break the
  "same order on both sides" property above. Node x/y are computed explicitly
  (`arrangement="fixed"`) as a simple stacked layout, proportional to each
  category's row count on that side.
- **Long tail folds into "Other"**: the categorical palette below has 12
  hues, extended from the data-viz skill's base 8 (see `CATEGORICAL_HUES` for
  how the extra 4 were chosen and validated). Beyond `max_categories`
  distinct categories, the smallest (by combined old + new count) are
  grouped into a single gray "Other" bucket rather than reusing or
  generating further hues. Category ranking for "Other" selection uses
  combined old+new count, but the display order still follows the old-side-
  descending rule above.
- **Flow color follows the source category**: each link is colored (at
  reduced opacity) by its *old_col* category, not the target, since the
  reader's eye is meant to follow "where did category X go" rather than
  "where did category Y come from."
- **Not weighted**: each row counts once. If rows should carry a numeric
  weight (e.g. revenue) instead of a plain count, aggregate that weight into
  a row-count-equivalent column before calling this function - true weighted
  flows aren't implemented here.
"""

import pandas as pd
import plotly.graph_objects as go


# Fixed categorical order from the project's data-viz palette: the base 8 hues
# plus 4 more (lime, teal, azure, rose) added to raise the cap to 12. The
# extra 4 were chosen in OKLCH by greedily maximizing worst-case CVD
# separation (protan/deutan Machado-2009 simulation) against the growing
# palette, restricted to the hue-family gaps between the original 8 (so each
# reads as its own distinct family rather than a same-hue/different-lightness
# duplicate), then re-validated as a full set with
# `validate_palette.js "<all 12>" --mode light --pairs all` (the stricter
# all-pairs check, since Sankey ribbons can cross and place any two
# categories' colors side by side, not just adjacent-rank ones - unlike a
# simple stacked bar). Result: adjacent-pairs worst ΔE 16.3 (comfortably above
# the 12 target); all-pairs worst ΔE 11.2 (orange/green, in the 8-12 floor
# band - legal because this chart always ships visible node labels as the
# required secondary encoding). Order is the CVD-safety mechanism - never
# reassign hues to a different category ranking or cycle past 12.
CATEGORICAL_HUES = [
    "#2a78d6",  # blue
    "#1baf7a",  # aqua
    "#eda100",  # yellow
    "#008300",  # green
    "#4a3aa7",  # violet
    "#e34948",  # red
    "#e87ba4",  # magenta
    "#eb6834",  # orange
    "#a2b970",  # lime
    "#00c9e6",  # teal
    "#005f8a",  # azure
    "#c972b7",  # rose
]
OTHER_COLOR = "#898781"  # muted ink - reserved for the folded long tail, never a series hue
LINK_ALPHA = 0.45
NODE_PAD = 0.02  # vertical gap between stacked nodes, as a fraction of plot height


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    """Convert '#rrggbb' to an 'rgba(r, g, b, a)' string, for translucent Sankey links."""
    hex_color = hex_color.lstrip("#")
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (0, 2, 4))
    return f"rgba({r}, {g}, {b}, {alpha})"


def _category_order(old_counts: pd.Series, new_counts: pd.Series) -> list:
    """
    Rank every category once: `old_col` categories first (already descending,
    since `old_counts` comes from `value_counts()`), then any category seen
    only in `new_col`, descending by its own count. This single order is
    reused for both node color assignment and vertical position on both
    sides of the diagram.
    """
    old_only_order = list(old_counts.index)
    new_only = [c for c in new_counts.index if c not in old_counts.index]
    return old_only_order + new_only


def _fold_long_tail(order: list, old_counts: pd.Series, new_counts: pd.Series, max_categories: int) -> tuple:
    """
    If there are more categories than `max_categories`, keep the top
    `max_categories - 1` by combined old+new count and fold the rest into a
    single "Other" bucket, appended at the end of `order`. Returns
    `(new_order, dropped_categories)`; `dropped_categories` is empty when
    nothing needed folding.
    """
    if len(order) <= max_categories:
        return order, set()

    combined = old_counts.add(new_counts, fill_value=0)
    keep = set(combined.sort_values(ascending=False).index[: max_categories - 1])
    dropped = set(order) - keep
    folded_order = [c for c in order if c in keep] + ["Other"]
    return folded_order, dropped


def _assign_colors(order: list) -> dict:
    """Map each category to a fixed hue in `order`, except 'Other', which always gets the muted gray."""
    colors = {}
    hue_i = 0
    for cat in order:
        if cat == "Other":
            colors[cat] = OTHER_COLOR
        else:
            colors[cat] = CATEGORICAL_HUES[hue_i]
            hue_i += 1
    return colors


def _stack_positions(order: list, sizes: pd.Series, pad: float = NODE_PAD) -> dict:
    """
    Compute a center-y in [0, 1] for each category in `order`, stacked top to
    bottom in that order with a small gap between nodes, each node's height
    proportional to its count in `sizes`. A category absent from `sizes`
    (e.g. a new-only category has no presence on the old side) gets height 0
    and sits at the same y as the node above it - harmless, since a
    zero-flow node has no visible link to draw at that position anyway.
    """
    total = sum(sizes.get(cat, 0) for cat in order)
    if total == 0:
        return {cat: 0.5 for cat in order}

    n = len(order)
    total_pad = pad * (n - 1) if n > 1 else 0
    usable = max(1 - total_pad, 0.01)

    positions = {}
    cursor = 0.0
    for cat in order:
        height = (sizes.get(cat, 0) / total) * usable
        positions[cat] = min(cursor + height / 2, 0.999)
        cursor += height + pad
    return positions


def plot_category_shift_sankey(
    df: pd.DataFrame,
    old_col: str,
    new_col: str,
    max_categories: int = 8,
    title: str | None = None,
) -> go.Figure:
    """
    Draw a two-column Sankey diagram showing how `old_col` categories map to
    `new_col` categories, one flow per row of `df`.

    Categories are ordered by descending count in `old_col` (any category
    seen only in `new_col` is appended after, by its own descending count),
    and that same order fixes vertical position on both the old (left) and
    new (right) side, so an unchanged category lines up straight across and
    any diagonal flow reads as movement. See the module docstring for the
    rationale behind the fixed layout, color assignment, and "Other" folding.

    Parameters
    ----------
    df             : DataFrame containing `old_col` and `new_col`.
    old_col        : Column holding the "before" category, drawn on the left.
    new_col        : Column holding the "after" category, drawn on the right.
    max_categories : Maximum number of distinct color slots (<= 12, the size
                     of the categorical palette). Categories beyond this,
                     ranked by combined old+new count, are folded into a
                     single gray "Other" node on each side.
    title          : Optional chart title.

    Returns
    -------
    A `plotly.graph_objects.Figure`. Call `.show()` or `.write_html(...)`.
    """
    if max_categories < 2:
        raise ValueError(f"max_categories must be >= 2, got: {max_categories}")
    if max_categories > len(CATEGORICAL_HUES):
        raise ValueError(
            f"max_categories must be <= {len(CATEGORICAL_HUES)} (the palette size), got: {max_categories}"
        )

    old_counts = df[old_col].value_counts()
    new_counts = df[new_col].value_counts()

    order = _category_order(old_counts, new_counts)
    order, dropped = _fold_long_tail(order, old_counts, new_counts, max_categories)

    old_side = df[old_col].where(~df[old_col].isin(dropped), "Other")
    new_side = df[new_col].where(~df[new_col].isin(dropped), "Other")

    old_side_counts = old_side.value_counts()
    new_side_counts = new_side.value_counts()

    colors = _assign_colors(order)
    old_y = _stack_positions(order, old_side_counts)
    new_y = _stack_positions(order, new_side_counts)

    n = len(order)
    index_of = {cat: i for i, cat in enumerate(order)}

    flows = (
        pd.DataFrame({"old": old_side, "new": new_side})
        .value_counts()
        .reset_index(name="count")
    )

    fig = go.Figure(
        go.Sankey(
            arrangement="fixed",
            node=dict(
                label=order + order,
                color=[colors[c] for c in order] * 2,
                x=[0.001] * n + [0.999] * n,
                y=[old_y[c] for c in order] + [new_y[c] for c in order],
                pad=10,
                line=dict(width=0),
                hovertemplate="%{label}: %{value:,}<extra></extra>",
            ),
            link=dict(
                source=flows["old"].map(index_of),
                target=flows["new"].map(lambda c: index_of[c] + n),
                value=flows["count"],
                color=[_hex_to_rgba(colors[c], LINK_ALPHA) for c in flows["old"]],
                hovertemplate="%{source.label} -> %{target.label}: %{value:,}<extra></extra>",
            ),
        )
    )

    fig.update_layout(
        title=title,
        font=dict(size=13),
        annotations=[
            dict(x=0.001, y=1.05, xref="paper", yref="paper", text=f"<b>{old_col}</b>", showarrow=False),
            dict(x=0.999, y=1.05, xref="paper", yref="paper", text=f"<b>{new_col}</b>", showarrow=False),
        ],
    )
    return fig
