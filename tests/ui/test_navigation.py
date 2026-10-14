"""Previous/next neighbour logic (no rendering)."""

from types import SimpleNamespace

from ui.navigation import NavItem, neighbours


def item(url_path: str, phase_key: str | None = None) -> NavItem:
    return NavItem(page=SimpleNamespace(url_path=url_path, title=url_path.upper()), phase_key=phase_key)


ITEMS = [item(""), item("ground-truth", "ground_truth"), item("fusion", "fusion"), item("last")]


def test_middle_page_has_both_neighbours():
    previous, following = neighbours(ITEMS, "ground-truth")
    assert previous.page.url_path == "" and following.page.url_path == "fusion"


def test_first_and_last_pages():
    assert neighbours(ITEMS, "")[0] is None
    assert neighbours(ITEMS, "last")[1] is None


def test_unknown_page_has_no_links():
    assert neighbours(ITEMS, "nowhere") == (None, None)


def test_labels_flag_unimplemented_phases(monkeypatch):
    import ui.navigation as navigation

    monkeypatch.setitem(navigation.PHASE_BY_KEY, "future", SimpleNamespace(implemented=False))
    monkeypatch.setitem(navigation.PHASE_BY_KEY, "done", SimpleNamespace(implemented=True))
    assert item("x", "done").label == "X"
    assert item("y", "future").label == "Y (not implemented yet)"
    assert item("z").label == "Z"  # not a phase
