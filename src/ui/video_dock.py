"""Miniplayer de vídeo acoplável (Dock) e Picture-in-Picture (PiP) via QVideoSink + QPainter.

Usa `QVideoSink` em vez de `QVideoWidget` para evitar superfícies nativas separadas:
  - Transições suaves entre acoplado (Esquerda/Direita/Topo/Base) e PiP flutuante
    sem piscar nem bugs de z-order no Wayland/X11.
  - Capturas de tela (`grab()`) incluem o frame real do vídeo.
  - Barra de título compacta com arraste livre + botões rápidos (←, ↑, →, PiP, ×).
"""

from __future__ import annotations

from typing import Optional
from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QPainter
from PySide6.QtWidgets import (
    QDockWidget,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QWidget,
)


class VideoFrameWidget(QWidget):
    """Renderiza frames de vídeo recebidos de um QVideoSink preservando proporção."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(160, 96)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self._image: Optional[QImage] = None
        self._placeholder = "Miniplayer de Vídeo"

    def on_video_frame(self, frame) -> None:
        """Slot conectado ao `QVideoSink.videoFrameChanged`."""
        if not self.isVisible():
            return
        if frame is None or not frame.isValid():
            return
        img = frame.toImage()
        if not img.isNull():
            self._image = img
            self.update()

    def clear(self, placeholder: str = "Miniplayer de Vídeo") -> None:
        self._image = None
        self._placeholder = placeholder
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)

        w = self.width()
        h = self.height()
        p.fillRect(0, 0, w, h, QColor("#020617"))

        if self._image is not None and not self._image.isNull():
            iw = self._image.width()
            ih = self._image.height()
            if iw > 0 and ih > 0:
                scale = min(w / iw, h / ih)
                dw = iw * scale
                dh = ih * scale
                dx = (w - dw) * 0.5
                dy = (h - dh) * 0.5
                p.drawImage(QRectF(dx, dy, dw, dh), self._image)
                return

        p.setFont(QFont("Sans", 9))
        p.setPen(QColor("#64748B"))
        p.drawText(QRectF(8, 8, max(1, w - 16), max(1, h - 16)), Qt.AlignmentFlag.AlignCenter, self._placeholder)


class VideoDockWidget(QDockWidget):
    """QDockWidget compacto para vídeo: arrastável em dock + botões rápidos + PiP flutuante."""

    dock_area_requested = Signal(object)  # Qt.DockWidgetArea
    pip_toggled = Signal(bool)
    hide_requested = Signal()

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("Miniplayer de Vídeo", parent)
        self.setObjectName("videoDock")
        self.setAllowedAreas(
            Qt.DockWidgetArea.LeftDockWidgetArea
            | Qt.DockWidgetArea.RightDockWidgetArea
            | Qt.DockWidgetArea.TopDockWidgetArea
            | Qt.DockWidgetArea.BottomDockWidgetArea
        )
        self.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )

        self._updating_flags = False
        self._last_dock_area = Qt.DockWidgetArea.RightDockWidgetArea

        self._build_title_bar()

        body = QFrame()
        body.setObjectName("videoMiniplayer")
        body_layout = QHBoxLayout(body)
        body_layout.setContentsMargins(4, 4, 4, 4)
        body_layout.setSpacing(0)

        self.frame_widget = VideoFrameWidget(body)
        body_layout.addWidget(self.frame_widget)
        self.setWidget(body)

        self.topLevelChanged.connect(self._on_top_level_changed)
        self.dockLocationChanged.connect(self._on_dock_location_changed)

    def _build_title_bar(self) -> None:
        bar = QFrame(self)
        bar.setObjectName("videoDockTitleBar")
        bar.setStyleSheet(
            """
            QFrame#videoDockTitleBar {
                background-color: #0F172A;
                border-bottom: 1px solid #1E293B;
            }
            QFrame#videoDockTitleBar QLabel {
                color: #CBD5E1;
                font-size: 11px;
                font-weight: 600;
            }
            QFrame#videoDockTitleBar QPushButton {
                background-color: #1E293B;
                color: #E2E8F0;
                border: 1px solid #334155;
                border-radius: 3px;
                padding: 1px 5px;
                font-size: 11px;
                min-height: 18px;
            }
            QFrame#videoDockTitleBar QPushButton:hover {
                background-color: #334155;
                border-color: #64748B;
            }
            QFrame#videoDockTitleBar QPushButton:checked {
                background-color: #0D4CD9;
                border-color: #3B82F6;
                color: #FFFFFF;
                font-weight: bold;
            }
            """
        )

        layout = QHBoxLayout(bar)
        layout.setContentsMargins(8, 3, 6, 3)
        layout.setSpacing(3)

        self.lbl_title = QLabel("Vídeo")
        self.lbl_title.setToolTip("Arraste esta barra para acoplar (Esquerda, Direita, Topo) ou soltar em PiP")

        self.btn_dock_left = QPushButton("←")
        self.btn_dock_left.setToolTip("Acoplar à esquerda dos gráficos")
        self.btn_dock_left.setFixedWidth(24)
        self.btn_dock_left.clicked.connect(
            lambda: self.dock_area_requested.emit(Qt.DockWidgetArea.LeftDockWidgetArea)
        )

        self.btn_dock_top = QPushButton("↑")
        self.btn_dock_top.setToolTip("Acoplar acima dos gráficos")
        self.btn_dock_top.setFixedWidth(24)
        self.btn_dock_top.clicked.connect(
            lambda: self.dock_area_requested.emit(Qt.DockWidgetArea.TopDockWidgetArea)
        )

        self.btn_dock_right = QPushButton("→")
        self.btn_dock_right.setToolTip("Acoplar à direita dos gráficos")
        self.btn_dock_right.setFixedWidth(24)
        self.btn_dock_right.clicked.connect(
            lambda: self.dock_area_requested.emit(Qt.DockWidgetArea.RightDockWidgetArea)
        )

        self.btn_pip = QPushButton("PiP")
        self.btn_pip.setCheckable(True)
        self.btn_pip.setToolTip("Alternar janela flutuante Picture-in-Picture (sempre no topo)")
        self.btn_pip.clicked.connect(self._on_pip_clicked)

        self.btn_hide = QPushButton("×")
        self.btn_hide.setToolTip("Ocultar vídeo e exibir apenas os gráficos")
        self.btn_hide.setFixedWidth(22)
        self.btn_hide.clicked.connect(self.hide_requested.emit)

        layout.addWidget(self.lbl_title, 1)
        layout.addWidget(self.btn_dock_left)
        layout.addWidget(self.btn_dock_top)
        layout.addWidget(self.btn_dock_right)
        layout.addWidget(self.btn_pip)
        layout.addWidget(self.btn_hide)

        self.setTitleBarWidget(bar)

    @property
    def last_dock_area(self) -> Qt.DockWidgetArea:
        return self._last_dock_area

    def _on_dock_location_changed(self, area: Qt.DockWidgetArea) -> None:
        if area != Qt.DockWidgetArea.NoDockWidgetArea:
            self._last_dock_area = area

    def _on_pip_clicked(self, checked: bool) -> None:
        self.set_pip_mode(checked)

    def set_pip_mode(self, floating: bool, default_size: QSize = QSize(384, 240)) -> None:
        """Alterna entre janela flutuante PiP (sempre no topo) e acoplada."""
        if self.isFloating() != floating:
            # setFloating() dispara topLevelChanged -> _on_top_level_changed,
            # que atualiza estilo, botão e emite pip_toggled uma única vez.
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
            if default_size is not None and (self.width() < 260 or self.height() < 160):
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
            self._apply_floating_window_style(default_size=QSize(384, 240))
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
        # Fecha apenas ocultando o dock e notificando o controlador (mantém o vídeo tocando)
        event.ignore()
        self.hide_requested.emit()
