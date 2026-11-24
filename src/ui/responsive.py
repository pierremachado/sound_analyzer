"""Utilitários de layout responsivo para Qt6 (FlowLayout e faixas de largura)."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from PySide6.QtCore import QPoint, QRect, QSize, Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QLayout,
    QLayoutItem,
    QSizePolicy,
    QWidget,
)


class LayoutTier(str, Enum):
    """Faixas responsivas baseadas na largura útil da janela principal."""

    COMPACT = "compact"  # ~25% da tela (< 640 px)
    MEDIUM = "medium"    # ~50% da tela (640 - 1019 px)
    WIDE = "wide"        # ~75% da tela (1020 - 1359 px)
    FULL = "full"        # ~100% da tela (>= 1360 px)


def classify_layout_tier(width: int) -> LayoutTier:
    """Classifica a largura atual da janela em uma das 4 faixas responsivas."""
    if width < 640:
        return LayoutTier.COMPACT
    if width < 1020:
        return LayoutTier.MEDIUM
    if width < 1360:
        return LayoutTier.WIDE
    return LayoutTier.FULL


def make_control_group(*widgets: QWidget, spacing: int = 6) -> QWidget:
    """Agrupa controles relacionados (ex.: Label + Combo) como bloco indivisível."""
    group = QWidget()
    group.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Fixed)
    layout = QHBoxLayout(group)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(spacing)
    for widget in widgets:
        layout.addWidget(widget)
    return group


class ElidedLabel(QLabel):
    """QLabel de linha única que aplica elisão (...) dinamicamente conforme a largura real."""

    def __init__(
        self,
        text: str = "",
        elide_mode: Qt.TextElideMode = Qt.TextElideMode.ElideMiddle,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(text, parent)
        self._elide_mode = elide_mode
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def paintEvent(self, _event) -> None:  # noqa: N802
        painter = QPainter(self)
        rect = self.contentsRect()
        elided = self.fontMetrics().elidedText(
            self.text(),
            self._elide_mode,
            max(0, rect.width()),
        )
        painter.setPen(self.palette().color(self.foregroundRole()))
        painter.drawText(rect, int(self.alignment() | Qt.AlignmentFlag.AlignVCenter), elided)


class FlowLayout(QLayout):
    """Layout Qt com quebra automática de linha (equivalente a CSS flex-wrap).

    Suporta alinhamento vertical centralizado por linha, ignora widgets ocultos
    e pode opcionalmente alinhar o último item à direita quando tudo couber em
    uma única linha.
    """

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        margin: int = -1,
        h_spacing: int = 8,
        v_spacing: int = 6,
        align_last_right_on_single_row: bool = False,
    ) -> None:
        super().__init__(parent)
        self._items: list[QLayoutItem] = []
        self._h_spacing = h_spacing
        self._v_spacing = v_spacing
        self._align_last_right = align_last_right_on_single_row
        if margin >= 0:
            self.setContentsMargins(margin, margin, margin, margin)

    def setHorizontalSpacing(self, spacing: int) -> None:  # noqa: N802
        self._h_spacing = max(0, int(spacing))
        self.invalidate()

    def setVerticalSpacing(self, spacing: int) -> None:  # noqa: N802
        self._v_spacing = max(0, int(spacing))
        self.invalidate()

    def horizontalSpacing(self) -> int:  # noqa: N802
        return self._h_spacing

    def verticalSpacing(self) -> int:  # noqa: N802
        return self._v_spacing

    def addItem(self, item: QLayoutItem) -> None:  # noqa: N802
        self._items.append(item)

    def count(self) -> int:
        return len(self._items)

    def itemAt(self, index: int) -> Optional[QLayoutItem]:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items[index]
        return None

    def takeAt(self, index: int) -> Optional[QLayoutItem]:  # noqa: N802
        if 0 <= index < len(self._items):
            return self._items.pop(index)
        return None

    def expandingDirections(self) -> Qt.Orientation:  # noqa: N802
        return Qt.Orientation(0)

    def hasHeightForWidth(self) -> bool:  # noqa: N802
        return True

    def heightForWidth(self, width: int) -> int:  # noqa: N802
        return self._do_layout(QRect(0, 0, width, 0), test_only=True)

    def setGeometry(self, rect: QRect) -> None:  # noqa: N802
        super().setGeometry(rect)
        self._do_layout(rect, test_only=False)

    def sizeHint(self) -> QSize:  # noqa: N802
        return self.minimumSize()

    def minimumSize(self) -> QSize:  # noqa: N802
        size = QSize(0, 0)
        for item in self._items:
            if item.isEmpty():
                continue
            size = size.expandedTo(item.minimumSize())
        margins = self.contentsMargins()
        size += QSize(margins.left() + margins.right(), margins.top() + margins.bottom())
        return size

    def _do_layout(self, rect: QRect, *, test_only: bool) -> int:
        margins = self.contentsMargins()
        effective = rect.adjusted(margins.left(), margins.top(), -margins.right(), -margins.bottom())
        avail_w = max(1, effective.width())

        rows: list[list[tuple[QLayoutItem, QSize]]] = []
        current_row: list[tuple[QLayoutItem, QSize]] = []
        row_width = 0

        for item in self._items:
            if item.isEmpty():
                continue
            hint = item.sizeHint()
            item_w = min(hint.width(), avail_w)
            item_size = QSize(item_w, hint.height())
            needed = item_w if not current_row else (row_width + self._h_spacing + item_w)
            if current_row and needed > avail_w:
                rows.append(current_row)
                current_row = [(item, item_size)]
                row_width = item_w
            else:
                current_row.append((item, item_size))
                row_width = needed

        if current_row:
            rows.append(current_row)

        y = effective.y()
        single_row = len(rows) == 1
        for row_idx, row in enumerate(rows):
            row_h = max(sz.height() for _, sz in row)
            x = effective.x()
            for item_idx, (item, sz) in enumerate(row):
                draw_x = x
                if (
                    self._align_last_right
                    and single_row
                    and len(row) > 1
                    and item_idx == len(row) - 1
                ):
                    right_x = effective.right() - sz.width() + 1
                    if right_x > draw_x:
                        draw_x = right_x
                draw_y = y + (row_h - sz.height()) // 2
                if not test_only:
                    item.setGeometry(QRect(QPoint(draw_x, draw_y), sz))
                x = draw_x + sz.width() + self._h_spacing
            y += row_h
            if row_idx < len(rows) - 1:
                y += self._v_spacing

        return (y - rect.y()) + margins.bottom()
