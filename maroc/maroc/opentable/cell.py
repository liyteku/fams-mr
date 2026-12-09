"""The open table's scene: the cell (layout.CellParams), the regions of its
task area, and the things people have put on it.

The task area is split into nine regions, three rows (front, centre, back:
the front rail's side, the strip both rails' arms reach, the back rail's
side) by three columns (left, middle, right). Each is a Zone that takes
several things (many=True): "put it on the left", "bring everything to the
front" name them, and the centre row is where the front and back arms pass
things to each other.
"""

from __future__ import annotations

from maroc.opentable.layout import CellParams, cell_config
from maroc.sim.scene import BoxObject, Fixture, SceneConfig, Zone

ROWS = ("front", "center", "back")
COLS = ("left", "middle", "right")
ROW_ZH = {"front": "前排", "center": "中排", "back": "后排"}
COL_ZH = {"left": "左边", "middle": "中间", "right": "右边"}
REGION_RGBA = (0.95, 0.95, 0.95, 0.10)
REGION_RGBA_ALT = (0.80, 0.80, 0.80, 0.10)
CENTER_RGBA = (0.35, 0.75, 0.95, 0.16)


def region_name(row: str, col: str) -> str:
    return "center" if (row, col) == ("center", "middle") else f"{row}_{col}"


def regions(p: CellParams) -> tuple[Zone, ...]:
    """The nine regions of the task area, front row first, left to right."""
    ax, ay = p.area
    w, d = 2 * ax / 3, 2 * ay / 3
    out = []
    for i, row in enumerate(ROWS):
        for j, col in enumerate(COLS):
            cx, cy = -ax + w * (j + 0.5), -ay + d * (i + 0.5)
            out.append(Zone(region_name(row, col), (round(cx, 4), round(cy, 4)),
                            (round(w / 2, 4), round(d / 2, 4)), shared=True, many=True,
                            area=True, rgba=CENTER_RGBA if row == "center" else
                            (REGION_RGBA if (i + j) % 2 == 0 else REGION_RGBA_ALT)))
    return tuple(out)


# Whole rows and columns are places too: "put them in the
# front row", "move everything to the left" name three regions at once; a
# model naming one of them put three things into a 10 cm strip that already
# held one, and no plan fitted. Not drawn (the regions are); after the nine
# regions, so the region a thing is in is still the first zone found there.
LINES = {"front_row": "前排", "center_row": "中间一排", "back_row": "后排",
         "left_side": "左边", "middle_column": "中间一列", "right_side": "右边"}
# The areas' Chinese names. Only the centre's starts with
# "中间": options are typed from their first words, and "the middle of the
# table" went to "中间左边" and "中间右边" (the centre row's left and right)
# while those were their names.
AREA_ZH = {region_name(r, c): (f"{ROW_ZH[r]}{COL_ZH[c]}" if (r, c) != ("center", "middle")
                               else "中间") for r in ROWS for c in COLS}
# The words that name a whole row or column: one is offered to the
# translator only when the instruction says one of them (review.Cell.said).
# Offered always, the middle row and the middle column drew "the middle of the
# table" (the centre region) to themselves, in every way of asking.
LINE_WORDS = {
    "front_row": r"前排|前面|前边|\bfront\b",
    "center_row": r"中间(?:的|那|这)?一?排|中排|\bmiddle row\b|\bcent(?:er|re) row\b",
    "back_row": r"后排|后面|后边|\bback\b|\brear\b",
    "left_side": r"左边|左侧|左面|左半|\bleft\b",
    "middle_column": r"中间(?:的|那|这)?一?列|中列|\bmiddle column\b",
    "right_side": r"右边|右侧|右面|右半|\bright\b",
}
assert set(LINE_WORDS) == set(LINES)
# The words that name a row or a column within an area's name: an area is
# named when the instruction says its row's and its column's (the centre:
# "中间"). B4 prefers replies whose areas the instruction names
# (review.Cell.supports).
ROW_WORDS = {"front": r"前排|前面|前边|前方|\bfront\b",
             "center": r"中排|中间|中央|正中|\bmiddle\b|\bcent(?:er|re)\b",
             "back": r"后排|后面|后边|后方|\bback\b|\brear\b"}
COL_WORDS = {"left": r"左|\bleft\b", "middle": r"中间|中央|正中|\bmiddle\b|\bcent(?:er|re)\b",
             "right": r"右|\bright\b"}


def area_words(name: str) -> tuple[str, ...] | None:
    """The patterns an instruction names an area or a row or column by (all
    of them), or None if `name` is neither."""
    if name in LINE_WORDS:
        return (LINE_WORDS[name],)
    for r in ROWS:
        for c in COLS:
            if region_name(r, c) == name:
                return (COL_WORDS[c],) if name == "center" else (ROW_WORDS[r], COL_WORDS[c])
    return None


def lines(p: CellParams) -> tuple[Zone, ...]:
    ax, ay = p.area
    d, w = 2 * ay / 3, 2 * ax / 3
    out = []
    for i, row in enumerate(ROWS):
        out.append(Zone(f"{row}_row" if row != "center" else "center_row",
                        (0.0, round(-ay + d * (i + 0.5), 4)), (round(ax, 4), round(d / 2, 4)),
                        shared=True, many=True, area=True, rgba=(0.0, 0.0, 0.0, 0.0)))
    for j, (col, name) in enumerate(zip(COLS, ("left_side", "middle_column", "right_side"))):
        out.append(Zone(name, (round(-ax + w * (j + 0.5), 4), 0.0), (round(w / 2, 4), round(ay, 4)),
                        shared=True, many=True, area=True, rgba=(0.0, 0.0, 0.0, 0.0)))
    return tuple(out)


def scene_config(p: CellParams, things: tuple = ()) -> SceneConfig:
    """The cell with its regions and these things (BoxObjects, Fixtures,
    and trays: Zones)."""
    objects = tuple(t for t in things if isinstance(t, BoxObject))
    fixtures = tuple(t for t in things if isinstance(t, Fixture))
    trays = tuple(t for t in things if isinstance(t, Zone))
    return cell_config(p, objects=objects, fixtures=fixtures,
                       zones=regions(p) + lines(p) + trays)


def region_of(p: CellParams, xy) -> str | None:
    for z in regions(p):
        if z.contains(xy):
            return z.name
    return None
