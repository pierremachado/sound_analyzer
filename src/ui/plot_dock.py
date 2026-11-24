"""Dock arrastável e destacável (PiP) para os gráficos de Forma de Onda e FFT.

Permite empilhar gráficos verticalmente (padrão), alternar para lado a lado
em 1 clique (ideal para monitores ultrawide), arrastar livremente pela barra
de título para reorganizar ou soltar qualquer gráfico em janela flutuante PiP.
"""

from __future__ import annotations

from typing import Optional

from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QDockWidget,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QWidget,
)

from .responsive import ElidedLabel


class PlotDockWidget(QDockWidget):
    """QDockWidget leve com barra de arraste, alternância Vertical/Horizontal e PiP."""

    layout_toggle_requested = Signal()
    pip_toggled = Signal(bool)

    def __init__(
        self,
        title: str,
        plot_widget: QWidget,
        parent: Optional[QWidget] = None,
        *,
        object_name: str = "plotDock",
    ) -> None:
        super().__init__(title, parent)
        self.setObjectName(object_name)
        self.setMinimumSize(0, 0)
        self.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        self.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )

        self._updating_flags = False
        self._build_title_bar(title)
        self.setWidget(plot_widget)

        self.topLevelChanged.connect(self._on_top_level_changed)

    def _build_title_bar(self, title: str) -> None:
        bar = QFrame(self)
        bar.setObjectName("plotDockTitleBar")
        bar.setStyleSheet(
            """
            QFrame#plotDockTitleBar {
                background-color: #EDF2F9;
                border: 1px solid #D0D7E2;
                border-bottom: none;
                border-top-left-radius: 4px;
                border-top-right-radius: 4px;
            }
            QFrame#plotDockTitleBar QLabel#plotDockGrip {
                color: #94A3B8;
                font-size: 11px;
                font-weight: bold;
            }
            QFrame#plotDockTitleBar QLabel#plotDockTitle {
                color: #1A2332;
                font-size: 11px;
                font-weight: 700;
            }
            QFrame#plotDockTitleBar QPushButton {
                background-color: #FFFFFF;
                color: #334155;
                border: 1px solid #CBD5E1;
                border-radius: 3px;
                padding: 1px 6px;
                font-size: 10px;
                font-weight: 600;
                min-height: 17px;
            }
            QFrame#plotDockTitleBar QPushButton:hover {
                background-color: #E2E8F0;
                border-color: #64748B;
            }
            QFrame#plotDockTitleBar QPushButton:checked {
                background-color: #0D4CD9;
                border-color: #0A3BA8;
                color: #FFFFFF;
            }
            """
        )

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(7, 2, 5, 2)
        layout.setSpacing(5)

        grip = QLabel("⋮⋮")
        grip.setObjectName("plotDockGrip")
        grip.setToolTip("Arraste para mover este gráfico para cima, baixo, esquerda, direita ou fora da janela")

        self.lbl_title = ElidedLabel(title, Qt.TextElideMode.ElideRight)
        self.lbl_title.setObjectName("plotDockTitle")
        self.lbl_title.setToolTip("Arraste esta barra para reorganizar os gráficos")

        self.btn_toggle_layout = QPushButton("⇄")
        self.btn_toggle_layout.setFixedWidth(26)
        self.btn_toggle_layout.setToolTip("Alternar gráficos entre Empilhados (Vertical) e Lado a Lado (Horizontal)")
        self.btn_toggle_layout.clicked.connect(self.layout_toggle_requested.emit)

        self.btn_pip = QPushButton("PiP")
        self.btn_pip.setCheckable(True)
        self.btn_pip.setToolTip("Soltar este gráfico em janela flutuante PiP (sempre no topo) ou acoplar de volta")
        self.btn_pip.clicked.connect(self._on_pip_clicked)

        layout.addWidget(grip)
        layout.addWidget(self.lbl_title, 1)
        layout.addWidget(self.btn_toggle_layout)
        layout.addWidget(self.btn_pip)

        self.setTitleBarWidget(bar)

    def set_header_title(self, title: str) -> None:
        self.setWindowTitle(title)
        self.lbl_title.setText(title)

    def set_orientation_hint(self, is_vertical: bool) -> None:
        """Atualiza o ícone e tooltip do botão rápido de orientação."""
        if is_vertical:
            self.btn_toggle_layout.setText("⇄")
            self.btn_toggle_layout.setToolTip("Organizar gráficos Lado a Lado (Horizontal)")
        else:
            self.btn_toggle_layout.setText("⇅")
            self.btn_toggle_layout.setToolTip("Organizar gráficos Empilhados (Vertical)")

    def _on_pip_clicked(self, checked: bool) -> None:
        self.set_pip_mode(checked)

    def set_pip_mode(self, floating: bool, default_size: QSize = QSize(720, 360)) -> None:
        """Alterna entre janela flutuante PiP (sempre no topo) e acoplada."""
        if self.isFloating() != floating:
            self.setFloating(floating)
            return
        if floating:
            self._apply_floating_window_style(default_size=default_size)
        self.btn_pip.blockSignals(True)
        self.btn_pip.setChecked(self.isFloating())
        self.btn_pip.blockSignals(False)

    def _apply_floating_window_style(self, default_size: Optional[QSize] = None) -> None:
        if self._updating_flags or not self.isFloating():
            return
        self._updating_flags = True
        try:
            was_visible = self.isVisible()
            self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, True)
            if default_size is not None and (self.width() < 320 or self.height() < 200):
                self.resize(default_size)
            if was_visible:
                self.show()
                self.raise_()
        finally:
            self._updating_flags = False

    def _on_top_level_changed(self, floating: bool) -> None:
        if self._updating_flags:
            return
        if floating:
            self._apply_floating_window_style(default_size=QSize(720, 360))
        else:
            self._updating_flags = True
            try:
                was_visible = self.isVisible()
                self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, False)
                if was_visible:
                    self.show()
            finally:
                self._updating_flags = False
        self.btn_pip.blockSignals(True)
        self.btn_pip.setChecked(floating)
        self.btn_pip.blockSignals(False)
        self.pip_toggled.emit(floating)

    def closeEvent(self, event) -> None:  # noqa: N802
        # Se o usuário fechar a janela PiP flutuante pelo X do sistema, reacopla na janela principal
        if self.isFloating():
            event.ignore()
            self.set_pip_mode(False)
            return
        super().closeEvent(event)
