"""Previous / next links at the bottom of every page, in sidebar order."""

from __future__ import annotations

from dataclasses import dataclass

import streamlit as st

from ui.phases import PHASE_BY_KEY


@dataclass(frozen=True)
class NavItem:
    page: st.Page
    phase_key: str | None = None  # None for pages that are not phases (Overview, History)

    @property
    def label(self) -> str:
        phase = PHASE_BY_KEY.get(self.phase_key) if self.phase_key else None
        suffix = " (not implemented yet)" if phase is not None and not phase.implemented else ""
        return f"{self.page.title}{suffix}"


def neighbours(items: list[NavItem], current_url_path: str) -> tuple[NavItem | None, NavItem | None]:
    paths = [item.page.url_path for item in items]
    if current_url_path not in paths:
        return None, None
    index = paths.index(current_url_path)
    previous = items[index - 1] if index > 0 else None
    following = items[index + 1] if index + 1 < len(items) else None
    return previous, following


def footer(items: list[NavItem], current: st.Page) -> None:
    previous, following = neighbours(items, current.url_path)
    if previous is None and following is None:
        return
    st.divider()
    left, right = st.columns(2)
    if previous is not None:
        left.page_link(previous.page, label=f"← {previous.label}", icon=None)
    if following is not None:
        with right:
            # Right-aligned "next" link.
            _, inner = st.columns([1, 3])
            inner.page_link(following.page, label=f"{following.label} →", icon=None)
