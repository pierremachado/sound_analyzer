"""Janela dedicada de Espectrograma STFT (tempo x frequência x magnitude dBFS).

Permite analisar o comportamento espectral ao longo do tempo para:
  - Áudio ao vivo (microfone ou monitor do sistema): espectrograma deslizante em tempo real
  - Arquivos de áudio e vídeo com som: espectrograma STFT da faixa inteira ou janela móvel,
    com cursor sincronizado (playhead) e clique/arraste para navegar (seek) diretamente no tempo.
"""

from __future__ import annotations

from datetime import datetime
import math
from pathlib import Path
import time
from typing import Optional
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QImage, QMouseEvent, QPainter, QPen, QPolygonF
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from src.audio import LoadedAudio, format_timestamp
from src.spectral import (
    RollingStftBuffer,
    SpectrumResult,
    StftResult,
    compute_oscilloscope_spectrum,
    compute_stft_spectrogram,
)
from .plots import _format_freq_label, _nice_ticks
from .responsive import ElidedLabel, FlowLayout, make_control_group


# Pontos de controle (t em [0, 1], R, G, B) para gerar LUTs 256x4 RGBA sem dependências extras
_COLORMAP_STOPS: dict[str, list[tuple[float, int, int, int]]] = {
    "Inferno": [
        (0.00, 0, 0, 4),
        (0.14, 31, 12, 72),
        (0.29, 85, 15, 109),
        (0.43, 136, 34, 106),
        (0.57, 186, 54, 85),
        (0.71, 227, 89, 51),
        (0.86, 249, 140, 10),
        (1.00, 252, 255, 164),
    ],
    "Viridis": [
        (0.00, 68, 1, 84),
        (0.20, 65, 68, 135),
        (0.40, 42, 120, 142),
        (0.60, 34, 168, 132),
        (0.80, 122, 209, 81),
        (1.00, 253, 231, 37),
    ],
    "Magma": [
        (0.00, 0, 0, 4),
        (0.18, 28, 16, 68),
        (0.38, 114, 31, 129),
        (0.58, 182, 54, 121),
        (0.78, 241, 96, 93),
        (0.92, 254, 176, 120),
        (1.00, 252, 253, 191),
    ],
    "Ciano": [
        (0.00, 6, 11, 24),
        (0.25, 13, 44, 118),
        (0.50, 13, 110, 217),
        (0.75, 45, 212, 191),
        (0.92, 186, 245, 255),
        (1.00, 255, 255, 255),
    ],
    "Cinza": [
        (0.00, 8, 10, 14),
        (1.00, 250, 252, 255),
    ],
}

COLORMAP_NAMES: tuple[str, ...] = tuple(_COLORMAP_STOPS.keys())


def _build_lut(name: str) -> np.ndarray:
    """Gera tabela de cores RGBA8888 (256, 4) uint8 a partir dos pontos de controle."""
    stops = _COLORMAP_STOPS.get(name, _COLORMAP_STOPS["Inferno"])
    ts = np.array([s[0] for s in stops], dtype=np.float64)
    rs = np.array([s[1] for s in stops], dtype=np.float64)
    gs = np.array([s[2] for s in stops], dtype=np.float64)
    bs = np.array([s[3] for s in stops], dtype=np.float64)
    grid = np.linspace(0.0, 1.0, 256)
    lut = np.empty((256, 4), dtype=np.uint8)
    lut[:, 0] = np.clip(np.round(np.interp(grid, ts, rs)), 0, 255).astype(np.uint8)
    lut[:, 1] = np.clip(np.round(np.interp(grid, ts, gs)), 0, 255).astype(np.uint8)
    lut[:, 2] = np.clip(np.round(np.interp(grid, ts, bs)), 0, 255).astype(np.uint8)
    lut[:, 3] = 255
    return lut


COLORMAP_LUTS: dict[str, np.ndarray] = {name: _build_lut(name) for name in COLORMAP_NAMES}

STFT_FREQ_MODES: list[tuple[str, float, float, bool]] = [
    ("0 - 2 kHz", 0.0, 2000.0, False),
    ("0 - 5 kHz", 0.0, 5000.0, False),
    ("0 - 10 kHz", 0.0, 10000.0, False),
    ("0 - Nyquist", 0.0, 22050.0, False),
    ("Log (20 Hz - 20 kHz)", 20.0, 20000.0, True),
]


def _format_time_tick(sec: float, is_live: bool, span_sec: float = 10.0) -> str:
    if is_live:
        if abs(sec) < 0.05:
            return "0s"
        return f"{sec:.0f}s" if abs(sec) >= 2.0 else f"{sec:.1f}s"
    clamped = max(0.0, sec)
    if span_sec < 10.0:
        return f"{clamped:.1f}s"
    return format_timestamp(clamped)


class SpectrogramPlotWidget(QWidget):
    """Widget QPainter + QImage de alta taxa de quadros para espectrograma STFT."""

    seek_requested = Signal(float)
    cursor_readout = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(280, 180)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

        self._times_sec = np.empty(0, dtype=np.float64)
        self._freqs = np.empty(0, dtype=np.float64)
        self._mag_dbfs = np.empty((0, 0), dtype=np.float32)

        self._is_live = True
        self._t_min = -10.0
        self._t_max = 0.0
        self._f_min = 0.0
        self._f_max = 5000.0
        self._log_scale = False
        self._db_min = -95.0
        self._db_max = 0.0
        self._colormap = "Inferno"
        self._playhead_sec: Optional[float] = None
        self._allow_seek = False

        self._data_revision = 0
        self._cached_image: Optional[QImage] = None
        self._cached_img_bytes: Optional[bytes] = None
        self._cached_img_key: Optional[tuple] = None
        self._last_plot_rect = QRectF()

        self._hover_pos: Optional[QPointF] = None
        self._dragging_seek = False

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(820, 360)

    def set_colormap(self, name: str) -> None:
        if name in COLORMAP_LUTS and name != self._colormap:
            self._colormap = name
            self._cached_img_key = None
            self.update()

    def set_db_range(self, db_min: float, db_max: float = 0.0) -> None:
        lo = min(float(db_min), float(db_max) - 10.0)
        hi = float(db_max)
        if lo != self._db_min or hi != self._db_max:
            self._db_min = lo
            self._db_max = hi
            self._cached_img_key = None
            self.update()

    def set_freq_view(self, f_min: float, f_max: float, log_scale: bool) -> None:
        f_lo = max(20.0, float(f_min)) if log_scale else max(0.0, float(f_min))
        f_hi = max(f_lo + 10.0, float(f_max))
        if f_lo != self._f_min or f_hi != self._f_max or bool(log_scale) != self._log_scale:
            self._f_min = f_lo
            self._f_max = f_hi
            self._log_scale = bool(log_scale)
            self._cached_img_key = None
            self.update()

    def set_spectrogram(
        self,
        times_sec: np.ndarray,
        freqs: np.ndarray,
        mag_dbfs: np.ndarray,
        *,
        t_min: float,
        t_max: float,
        is_live: bool,
        playhead_sec: Optional[float] = None,
        allow_seek: bool = False,
    ) -> None:
        self._times_sec = times_sec
        self._freqs = freqs
        self._mag_dbfs = mag_dbfs
        self._t_min = float(t_min)
        self._t_max = max(float(t_max), self._t_min + 0.05)
        self._is_live = bool(is_live)
        self._playhead_sec = playhead_sec
        self._allow_seek = bool(allow_seek)
        self._data_revision += 1
        self.update()

    def set_time_window_and_playhead(
        self,
        *,
        t_min: float,
        t_max: float,
        playhead_sec: Optional[float],
    ) -> None:
        """Atualiza janela de tempo e playhead sem recriar a matriz STFT."""
        new_min = float(t_min)
        new_max = max(float(t_max), new_min + 0.05)
        if abs(new_min - self._t_min) > 1e-4 or abs(new_max - self._t_max) > 1e-4:
            self._t_min = new_min
            self._t_max = new_max
            self._cached_img_key = None
        self._playhead_sec = playhead_sec
        self.update()

    def clear(self) -> None:
        self._times_sec = np.empty(0, dtype=np.float64)
        self._freqs = np.empty(0, dtype=np.float64)
        self._mag_dbfs = np.empty((0, 0), dtype=np.float32)
        self._playhead_sec = None
        self._data_revision += 1
        self._cached_image = None
        self._cached_img_key = None
        self.update()

    def _compute_layout_rects(self, w: int, h: int) -> tuple[QRectF, QRectF]:
        compact = w < 520
        margin_l = 48 if compact else 58
        cbar_w = 12 if compact else 14
        cbar_gap = 10 if compact else 14
        cbar_labels = 38 if compact else 44
        margin_r = cbar_gap + cbar_w + cbar_labels
        margin_t = 12
        margin_b = 34 if compact else 38
        plot_rect = QRectF(
            margin_l,
            margin_t,
            max(16, w - margin_l - margin_r),
            max(16, h - margin_t - margin_b),
        )
        cbar_rect = QRectF(
            plot_rect.right() + cbar_gap,
            plot_rect.top(),
            cbar_w,
            plot_rect.height(),
        )
        return plot_rect, cbar_rect

    def _build_heatmap_image(self, img_w: int, img_h: int) -> Optional[QImage]:
        if (
            self._mag_dbfs.ndim != 2
            or self._mag_dbfs.size == 0
            or self._freqs.size < 2
            or self._times_sec.size < 1
        ):
            return None

        target_w = max(8, min(1400, int(img_w)))
        target_h = max(8, min(600, int(img_h)))
        f_lo = max(20.0, self._f_min) if self._log_scale else max(0.0, self._f_min)
        f_hi = max(f_lo + 10.0, self._f_max)

        key = (
            self._data_revision,
            target_w,
            target_h,
            round(self._t_min, 3),
            round(self._t_max, 3),
            round(f_lo, 2),
            round(f_hi, 2),
            self._log_scale,
            round(self._db_min, 1),
            round(self._db_max, 1),
            self._colormap,
        )
        if self._cached_image is not None and self._cached_img_key == key:
            return self._cached_image

        # 1. Mapeia linhas de pixel (topo = f_hi, base = f_lo) para bins de frequência
        if self._log_scale:
            y_freqs = np.geomspace(f_hi, f_lo, target_h)
        else:
            y_freqs = np.linspace(f_hi, f_lo, target_h)

        f_idx = np.searchsorted(self._freqs, y_freqs)
        f_idx = np.clip(f_idx, 0, self._freqs.size - 1)
        # Escolhe o bin mais próximo (esquerda vs direita)
        prev_idx = np.maximum(0, f_idx - 1)
        choose_prev = np.abs(self._freqs[prev_idx] - y_freqs) < np.abs(self._freqs[f_idx] - y_freqs)
        f_idx = np.where(choose_prev, prev_idx, f_idx)

        # 2. Mapeia colunas de pixel [t_min, t_max] para colunas STFT disponíveis
        t_grid = np.linspace(self._t_min, self._t_max, target_w)
        t_arr = self._times_sec
        t_first = float(t_arr[0])
        t_last = float(t_arr[-1])
        dt_est = (
            float(np.median(np.diff(t_arr)))
            if t_arr.size >= 2
            else max(0.02, (self._t_max - self._t_min) / 100.0)
        )
        pad = max(dt_est * 1.5, 0.02)

        t_idx = np.searchsorted(t_arr, t_grid)
        t_idx = np.clip(t_idx, 0, t_arr.size - 1)
        prev_t = np.maximum(0, t_idx - 1)
        choose_prev_t = np.abs(t_arr[prev_t] - t_grid) < np.abs(t_arr[t_idx] - t_grid)
        t_idx = np.where(choose_prev_t, prev_t, t_idx)

        # Extrai submatriz (target_h, target_w)
        sub = self._mag_dbfs[f_idx[:, None], t_idx[None, :]]

        # Máscara para regiões fora dos dados capturados ainda (ex.: início do scroll ao vivo)
        out_of_range = (t_grid < (t_first - pad)) | (t_grid > (t_last + pad))
        if np.any(out_of_range):
            sub = sub.copy()
            sub[:, out_of_range] = np.float32(self._db_min)

        # 3. Normaliza dBFS -> [0, 255] e aplica LUT RGBA
        inv_span = np.float32(255.0 / max(1.0, self._db_max - self._db_min))
        norm = np.clip((sub - np.float32(self._db_min)) * inv_span, 0.0, 255.0).astype(np.uint8)
        lut = COLORMAP_LUTS.get(self._colormap, COLORMAP_LUTS["Inferno"])
        rgba = np.ascontiguousarray(lut[norm])  # (target_h, target_w, 4)

        raw_bytes = rgba.tobytes()
        img = QImage(raw_bytes, target_w, target_h, target_w * 4, QImage.Format.Format_RGBA8888)
        self._cached_img_bytes = raw_bytes
        self._cached_image = img
        self._cached_img_key = key
        return img

    def _pos_to_tf(self, pos: QPointF) -> Optional[tuple[float, float]]:
        rect = self._last_plot_rect
        if rect.width() <= 1.0 or rect.height() <= 1.0 or not rect.contains(pos):
            return None
        tx = (pos.x() - rect.left()) / rect.width()
        ty = (rect.bottom() - pos.y()) / rect.height()
        t_val = self._t_min + tx * (self._t_max - self._t_min)
        f_lo = max(20.0, self._f_min) if self._log_scale else max(0.0, self._f_min)
        f_hi = max(f_lo + 10.0, self._f_max)
        if self._log_scale:
            log_lo = math.log10(f_lo)
            log_hi = math.log10(f_hi)
            f_val = 10.0 ** (log_lo + ty * (log_hi - log_lo))
        else:
            f_val = f_lo + ty * (f_hi - f_lo)
        return t_val, f_val

    def _lookup_db(self, t_val: float, f_val: float) -> float:
        if self._mag_dbfs.size == 0 or self._times_sec.size == 0 or self._freqs.size == 0:
            return float("nan")
        ti = int(np.argmin(np.abs(self._times_sec - t_val)))
        fi = int(np.argmin(np.abs(self._freqs - f_val)))
        return float(self._mag_dbfs[fi, ti])

    def _emit_cursor_info(self, pos: Optional[QPointF]) -> None:
        if pos is None:
            self.cursor_readout.emit("")
            return
        tf = self._pos_to_tf(pos)
        if tf is None:
            self.cursor_readout.emit("")
            return
        t_val, f_val = tf
        db_val = self._lookup_db(t_val, f_val)
        t_txt = f"{t_val:+.2f} s" if self._is_live else format_timestamp(max(0.0, t_val))
        f_txt = f"{f_val / 1000.0:.2f} kHz" if f_val >= 1000.0 else f"{f_val:.1f} Hz"
        db_txt = f"{db_val:+.1f} dBFS" if math.isfinite(db_val) else "---"
        self.cursor_readout.emit(f"Cursor: t = {t_txt}  |  f = {f_txt}  |  {db_txt}")

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        pos = event.position()
        self._hover_pos = pos
        self._emit_cursor_info(pos)
        if self._dragging_seek and self._allow_seek:
            rect = self._last_plot_rect
            if rect.width() > 1.0:
                tx = max(0.0, min(1.0, (pos.x() - rect.left()) / rect.width()))
                self.seek_requested.emit(self._t_min + tx * (self._t_max - self._t_min))
        self.update()

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._allow_seek:
            pos = event.position()
            if self._last_plot_rect.contains(pos):
                self._dragging_seek = True
                tx = max(0.0, min(1.0, (pos.x() - self._last_plot_rect.left()) / self._last_plot_rect.width()))
                self.seek_requested.emit(self._t_min + tx * (self._t_max - self._t_min))
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton and self._dragging_seek:
            self._dragging_seek = False
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def leaveEvent(self, _event) -> None:  # noqa: N802
        self._hover_pos = None
        self.cursor_readout.emit("")
        self.update()

    def paintEvent(self, _event) -> None:  # noqa: N802
        w = self.width()
        h = self.height()
        if w <= 2 or h <= 2:
            return

        plot_rect, cbar_rect = self._compute_layout_rects(w, h)
        self._last_plot_rect = plot_rect
        compact = w < 520

        p = QPainter(self)
        p.fillRect(0, 0, w, h, QColor("#0F172A"))

        # Área do espectrograma
        lut = COLORMAP_LUTS.get(self._colormap, COLORMAP_LUTS["Inferno"])
        bg_c = QColor(int(lut[0, 0]), int(lut[0, 1]), int(lut[0, 2]))
        p.fillRect(plot_rect, bg_c)

        img = self._build_heatmap_image(int(plot_rect.width()), int(plot_rect.height()))
        if img is not None:
            p.drawImage(plot_rect, img)
        else:
            p.setPen(QColor("#94A3B8"))
            p.setFont(QFont("Sans", 10))
            p.drawText(plot_rect, Qt.AlignmentFlag.AlignCenter, "Aguardando sinal de áudio para STFT...")

        f_lo = max(20.0, self._f_min) if self._log_scale else max(0.0, self._f_min)
        f_hi = max(f_lo + 10.0, self._f_max)
        log_lo = math.log10(f_lo) if self._log_scale else 0.0
        log_hi = math.log10(f_hi) if self._log_scale else 1.0

        def map_x(t_val: float) -> float:
            frac = (t_val - self._t_min) / max(1e-9, self._t_max - self._t_min)
            return plot_rect.left() + frac * plot_rect.width()

        def map_y(freq: float) -> float:
            if self._log_scale:
                frac = (math.log10(max(freq, f_lo)) - log_lo) / max(1e-9, log_hi - log_lo)
            else:
                frac = (freq - f_lo) / max(1e-9, f_hi - f_lo)
            return plot_rect.bottom() - frac * plot_rect.height()

        # Grade sutil sobreposta e ticks dos eixos
        p.setFont(QFont("Sans", 7 if compact else 8))
        grid_pen = QPen(QColor(255, 255, 255, 36), 1.0, Qt.PenStyle.DotLine)
        text_color = QColor("#CBD5E1")

        if self._log_scale:
            y_ticks = [
                f for f in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
                if f_lo <= f <= f_hi
            ]
        else:
            y_ticks = _nice_ticks(f_lo, f_hi, target_count=5 if plot_rect.height() < 220 else 7)

        last_y_label = 1e9
        for yt in y_ticks:
            py = map_y(float(yt))
            if plot_rect.top() - 1 <= py <= plot_rect.bottom() + 1:
                p.setPen(grid_pen)
                p.drawLine(QPointF(plot_rect.left(), py), QPointF(plot_rect.right(), py))
                if abs(py - last_y_label) >= 14:
                    p.setPen(text_color)
                    p.drawText(
                        QRectF(2, py - 8, plot_rect.left() - 7, 16),
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                        _format_freq_label(float(yt)),
                    )
                    last_y_label = py

        time_span = max(0.05, self._t_max - self._t_min)
        x_ticks = _nice_ticks(self._t_min, self._t_max, target_count=4 if compact else 7)
        last_x_right = -1e9
        for xt in x_ticks:
            px = map_x(float(xt))
            if plot_rect.left() - 1 <= px <= plot_rect.right() + 1:
                p.setPen(grid_pen)
                p.drawLine(QPointF(px, plot_rect.top()), QPointF(px, plot_rect.bottom()))
                lbl = _format_time_tick(float(xt), self._is_live, time_span)
                if px - 22 > last_x_right:
                    p.setPen(text_color)
                    p.drawText(
                        QRectF(px - 28, plot_rect.bottom() + 3, 56, 15),
                        Qt.AlignmentFlag.AlignCenter,
                        lbl,
                    )
                    last_x_right = px + 22

        # Rótulos dos eixos
        p.setFont(QFont("Sans", 8, QFont.Weight.DemiBold))
        p.setPen(QColor("#E2E8F0"))
        x_title = "Tempo Relativo (s)" if self._is_live else "Tempo da Mídia (clique ou arraste para navegar)"
        p.drawText(
            QRectF(plot_rect.left(), h - 17, plot_rect.width(), 15),
            Qt.AlignmentFlag.AlignCenter,
            "Tempo (s)" if compact else x_title,
        )
        p.save()
        p.translate(12, plot_rect.center().y())
        p.rotate(-90)
        p.drawText(
            QRectF(-plot_rect.height() / 2, -10, plot_rect.height(), 20),
            Qt.AlignmentFlag.AlignCenter,
            "Frequência (Hz)",
        )
        p.restore()

        # Cursor sincronizado de reprodução (playhead) no modo mídia
        if (
            self._playhead_sec is not None
            and math.isfinite(self._playhead_sec)
            and self._t_min <= self._playhead_sec <= self._t_max
        ):
            px = map_x(self._playhead_sec)
            p.save()
            p.setClipRect(plot_rect)
            p.setPen(QPen(QColor("#38BDF8"), 2.0))
            p.drawLine(QPointF(px, plot_rect.top()), QPointF(px, plot_rect.bottom()))
            p.setBrush(QColor("#38BDF8"))
            p.setPen(Qt.PenStyle.NoPen)
            tri = QPolygonF([
                QPointF(px - 5, plot_rect.top()),
                QPointF(px + 5, plot_rect.top()),
                QPointF(px, plot_rect.top() + 7),
            ])
            p.drawPolygon(tri)
            p.restore()

        # Mira de inspeção (hover crosshair)
        if self._hover_pos is not None and plot_rect.contains(self._hover_pos):
            p.save()
            p.setClipRect(plot_rect)
            p.setPen(QPen(QColor(255, 255, 255, 130), 1.0, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(self._hover_pos.x(), plot_rect.top()), QPointF(self._hover_pos.x(), plot_rect.bottom()))
            p.drawLine(QPointF(plot_rect.left(), self._hover_pos.y()), QPointF(plot_rect.right(), self._hover_pos.y()))
            p.restore()

        # Barra de cores (Colorbar dBFS)
        cb_rgba = np.ascontiguousarray(lut[::-1, :].reshape(256, 1, 4))
        cb_bytes = cb_rgba.tobytes()
        cb_img = QImage(cb_bytes, 1, 256, 4, QImage.Format.Format_RGBA8888)
        p.drawImage(cbar_rect, cb_img)
        p.setPen(QPen(QColor("#64748B"), 1.0))
        p.drawRect(cbar_rect)

        p.setFont(QFont("Sans", 7 if compact else 8))
        p.setPen(text_color)
        for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
            db_v = self._db_max - frac * (self._db_max - self._db_min)
            cy = cbar_rect.top() + frac * cbar_rect.height()
            p.drawText(
                QRectF(cbar_rect.right() + 4, cy - 8, 40, 16),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                f"{db_v:.0f}",
            )

        # Borda do gráfico principal
        p.setPen(QPen(QColor("#475569"), 1.0))
        p.drawRect(plot_rect)


class SpectrogramWindow(QMainWindow):
    """Janela dedicada para visualização e inspeção de Espectrograma STFT."""

    seek_requested = Signal(float)
    visibility_changed = Signal(bool)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        sample_rate: int = 44100,
        output_dir: Optional[Path] = None,
    ) -> None:
        super().__init__(parent)
        self.sample_rate = max(8000, int(sample_rate))
        self._output_dir = output_dir or (Path(__file__).resolve().parent.parent.parent / "outputs")

        self._is_media_mode = False
        self._source_label = "Entrada ao Vivo"
        self._loaded_audio: Optional[LoadedAudio] = None
        self._media_stft: Optional[StftResult] = None
        self._playhead_sec = 0.0

        self._live_buffer = RollingStftBuffer(max_columns=720)
        self._last_live_push_ts = 0.0

        self.setWindowTitle("Espectrograma STFT — Comportamento Espectral no Tempo")
        self.setMinimumSize(460, 320)
        self.resize(920, 480)
        self.setStyleSheet(
            """
            QMainWindow, QWidget#stftCentral {
                background-color: #0F172A;
                color: #E2E8F0;
            }
            QFrame#stftToolbar {
                background-color: #1E293B;
                border: 1px solid #334155;
                border-radius: 6px;
            }
            QFrame#stftToolbar QLabel {
                color: #CBD5E1;
                font-size: 12px;
                font-weight: 600;
            }
            QComboBox, QPushButton {
                padding: 3px 8px;
                border: 1px solid #475569;
                border-radius: 4px;
                background-color: #0F172A;
                color: #F1F5F9;
                font-size: 12px;
            }
            QComboBox QAbstractItemView {
                background-color: #1E293B;
                color: #F1F5F9;
                selection-background-color: #0D4CD9;
                selection-color: #FFFFFF;
            }
            QComboBox:hover, QPushButton:hover {
                border-color: #94A3B8;
            }
            QPushButton:checked {
                background-color: #0D4CD9;
                border-color: #2563EB;
                color: #FFFFFF;
                font-weight: 600;
            }
            QFrame#stftStatusBar {
                background-color: #1E293B;
                border: 1px solid #334155;
                border-radius: 5px;
            }
            """
        )

        self._build_ui()

    def _build_ui(self) -> None:
        central = QWidget(self)
        central.setObjectName("stftCentral")
        self.setCentralWidget(central)

        root = QVBoxLayout(central)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(8)

        # --- Barra de controles STFT ---
        toolbar = QFrame()
        toolbar.setObjectName("stftToolbar")
        tb_layout = FlowLayout(toolbar, h_spacing=10, v_spacing=6, align_last_right_on_single_row=True)
        tb_layout.setContentsMargins(10, 6, 10, 6)

        self.cmb_freq_mode = QComboBox()
        for label, _, _, _ in STFT_FREQ_MODES:
            self.cmb_freq_mode.addItem(label)
        self.cmb_freq_mode.setCurrentIndex(1)  # 0 - 5 kHz padrão
        self.cmb_freq_mode.currentIndexChanged.connect(self._apply_freq_mode)

        self.cmb_nfft = QComboBox()
        for nfft in (512, 1024, 2048, 4096):
            self.cmb_nfft.addItem(f"{nfft} am.", nfft)
        self.cmb_nfft.setCurrentIndex(2)  # 2048 padrão
        self.cmb_nfft.setToolTip("Tamanho da janela STFT: menor = melhor resolução temporal; maior = melhor resolução em frequência")
        self.cmb_nfft.currentIndexChanged.connect(self._on_nfft_changed)

        self.cmb_colormap = QComboBox()
        for cmap in COLORMAP_NAMES:
            self.cmb_colormap.addItem(cmap)
        self.cmb_colormap.currentTextChanged.connect(self._on_colormap_changed)

        self.cmb_db_floor = QComboBox()
        for floor in (-60, -80, -95, -110):
            self.cmb_db_floor.addItem(f"{floor} dB", float(floor))
        self.cmb_db_floor.setCurrentIndex(2)  # -95 dB padrão
        self.cmb_db_floor.currentIndexChanged.connect(self._on_db_floor_changed)

        self.cmb_time_view = QComboBox()
        self.cmb_time_view.currentIndexChanged.connect(self._on_time_view_changed)

        self.btn_clear = QPushButton("Limpar")
        self.btn_clear.setToolTip("Limpa o histórico temporal do espectrograma ao vivo")
        self.btn_clear.clicked.connect(self.clear_live_history)

        self.btn_stay_on_top = QPushButton("Fixar")
        self.btn_stay_on_top.setCheckable(True)
        self.btn_stay_on_top.setToolTip("Mantém a janela do espectrograma STFT sempre no topo")
        self.btn_stay_on_top.toggled.connect(self._on_stay_on_top_toggled)

        self.btn_save_png = QPushButton("Salvar PNG")
        self.btn_save_png.setToolTip("Salva imagem do espectrograma STFT em outputs/")
        self.btn_save_png.clicked.connect(self._on_save_png)

        tb_layout.addWidget(make_control_group(QLabel("Faixa:"), self.cmb_freq_mode, spacing=5))
        tb_layout.addWidget(make_control_group(QLabel("Janela STFT:"), self.cmb_nfft, spacing=5))
        tb_layout.addWidget(make_control_group(QLabel("Paleta:"), self.cmb_colormap, spacing=5))
        tb_layout.addWidget(make_control_group(QLabel("Piso:"), self.cmb_db_floor, spacing=5))
        tb_layout.addWidget(make_control_group(QLabel("Tempo:"), self.cmb_time_view, spacing=5))
        tb_layout.addWidget(
            make_control_group(self.btn_clear, self.btn_stay_on_top, self.btn_save_png, spacing=6)
        )
        root.addWidget(toolbar)

        # --- Plot STFT ---
        self.plot = SpectrogramPlotWidget(self)
        self.plot.seek_requested.connect(self.seek_requested.emit)
        self.plot.cursor_readout.connect(self._on_cursor_readout)
        root.addWidget(self.plot, 1)

        # --- Barra de status inferior ---
        status_frame = QFrame()
        status_frame.setObjectName("stftStatusBar")
        st_layout = QHBoxLayout(status_frame)
        st_layout.setContentsMargins(10, 5, 10, 5)
        st_layout.setSpacing(12)

        mono = QFont("Monospace", 9)
        mono.setStyleHint(QFont.StyleHint.TypeWriter)

        self.lbl_info = ElidedLabel("STFT ao vivo aguardando áudio...", Qt.TextElideMode.ElideRight)
        self.lbl_info.setFont(mono)
        self.lbl_info.setStyleSheet("color: #73E6FF;")

        self.lbl_cursor = QLabel("")
        self.lbl_cursor.setFont(mono)
        self.lbl_cursor.setStyleSheet("color: #59FF8C;")
        self.lbl_cursor.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)

        st_layout.addWidget(self.lbl_info, 1)
        st_layout.addWidget(self.lbl_cursor, 0)
        root.addWidget(status_frame)

        self._populate_time_options(is_media=False)
        self._update_nyquist_label()
        self._apply_freq_mode()

    @property
    def n_fft(self) -> int:
        return int(self.cmb_nfft.currentData() or 2048)

    def _populate_time_options(self, *, is_media: bool) -> None:
        self.cmb_time_view.blockSignals(True)
        self.cmb_time_view.clear()
        if is_media:
            self.cmb_time_view.addItem("Faixa Completa", 0.0)
            self.cmb_time_view.addItem("Seguir (10 s)", 10.0)
            self.cmb_time_view.addItem("Seguir (20 s)", 20.0)
            self.cmb_time_view.addItem("Seguir (40 s)", 40.0)
            self.cmb_time_view.setCurrentIndex(0)
        else:
            self.cmb_time_view.addItem("5 s", 5.0)
            self.cmb_time_view.addItem("10 s", 10.0)
            self.cmb_time_view.addItem("20 s", 20.0)
            self.cmb_time_view.addItem("30 s", 30.0)
            self.cmb_time_view.setCurrentIndex(1)  # 10 s padrão
        self.cmb_time_view.blockSignals(False)
        self.btn_clear.setVisible(not is_media)

    def _update_nyquist_label(self) -> None:
        nyq_khz = self.sample_rate / 2000.0
        self.cmb_freq_mode.setItemText(3, f"0 - Nyquist ({nyq_khz:.1f} kHz)")

    def sync_freq_mode(self, mode_index: int) -> None:
        idx = max(0, min(int(mode_index), len(STFT_FREQ_MODES) - 1))
        if idx != self.cmb_freq_mode.currentIndex():
            self.cmb_freq_mode.setCurrentIndex(idx)

    def _apply_freq_mode(self) -> None:
        idx = max(0, min(self.cmb_freq_mode.currentIndex(), len(STFT_FREQ_MODES) - 1))
        _, f_min, f_max_mode, is_log = STFT_FREQ_MODES[idx]
        nyquist = self.sample_rate / 2.0
        f_max = nyquist if idx == 3 else min(f_max_mode, nyquist)
        self.plot.set_freq_view(f_min, f_max, is_log)

    def _on_colormap_changed(self, name: str) -> None:
        self.plot.set_colormap(name)

    def _on_db_floor_changed(self, _idx: int) -> None:
        floor = float(self.cmb_db_floor.currentData() or -95.0)
        self.plot.set_db_range(floor, 0.0)

    def _on_nfft_changed(self, _idx: int) -> None:
        if self._is_media_mode and self._loaded_audio is not None:
            self._recompute_media_stft()
        else:
            self._live_buffer.clear()
            self.plot.clear()
            self._update_status_text()

    def _on_time_view_changed(self, _idx: int) -> None:
        if self._is_media_mode:
            self._refresh_media_view()
        else:
            self._refresh_live_view()

    def _on_stay_on_top_toggled(self, checked: bool) -> None:
        was_visible = self.isVisible()
        self.setWindowFlag(Qt.WindowType.WindowStaysOnTopHint, bool(checked))
        if was_visible:
            self.show()
            if checked:
                self.raise_()

    def _on_cursor_readout(self, text: str) -> None:
        self.lbl_cursor.setText(text)

    def _on_save_png(self) -> None:
        self._output_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = self._output_dir / f"stft_{stamp}.png"
        self.plot.grab().save(str(out_path), "PNG")
        self.lbl_cursor.setText(f"Salvo: outputs/{out_path.name}")

    def clear_live_history(self) -> None:
        self._live_buffer.clear()
        if not self._is_media_mode:
            self.plot.clear()
            self._update_status_text()

    def set_live_mode(self, source_label: str, sample_rate: int) -> None:
        """Alterna a janela STFT para modo ao vivo (microfone / monitor do sistema)."""
        switched = self._is_media_mode
        sr_changed = int(sample_rate) != self.sample_rate
        self._is_media_mode = False
        self._loaded_audio = None
        self._media_stft = None
        self._source_label = source_label or "Entrada ao Vivo"
        self.sample_rate = max(8000, int(sample_rate))
        self._update_nyquist_label()
        self._apply_freq_mode()

        if switched:
            self._populate_time_options(is_media=False)
        if switched or sr_changed:
            self._live_buffer.clear()
            self.plot.clear()

        self.setWindowTitle(f"Espectrograma STFT (Ao Vivo) — {self._source_label}")
        self._update_status_text()

    def push_live_samples(
        self,
        samples: np.ndarray,
        sample_rate: float,
        *,
        timestamp_sec: Optional[float] = None,
        precomputed_spec: Optional[SpectrumResult] = None,
    ) -> None:
        """Adiciona um quadro ao vivo ao espectrograma deslizante."""
        if self._is_media_mode:
            return

        arr = np.asarray(samples, dtype=np.float64).ravel()
        if arr.size < 64:
            return

        now = time.monotonic() if timestamp_sec is None else float(timestamp_sec)
        n_fft = self.n_fft

        # Reaproveita a FFT principal sem custo extra quando N_FFT coincide
        if (
            precomputed_spec is not None
            and arr.size == n_fft
            and precomputed_spec.freq_axis.size == (n_fft // 2) + 1
        ):
            spec = precomputed_spec
        else:
            if arr.size >= n_fft:
                seg = arr[-n_fft:]
            else:
                seg = np.zeros(n_fft, dtype=np.float64)
                seg[-arr.size :] = arr
            spec = compute_oscilloscope_spectrum(seg, sample_rate)

        self._live_buffer.push(
            spec.freq_axis,
            spec.mag_dbfs,
            now,
            sample_rate=sample_rate,
            n_fft=n_fft,
        )
        self._last_live_push_ts = now
        self._refresh_live_view()

    def _refresh_live_view(self) -> None:
        win_sec = float(self.cmb_time_view.currentData() or 10.0)
        t_rel, freqs, mat = self._live_buffer.get_snapshot(window_sec=win_sec)
        if mat.size == 0:
            return
        self.plot.set_spectrogram(
            t_rel,
            freqs,
            mat,
            t_min=-win_sec,
            t_max=0.0,
            is_live=True,
            playhead_sec=None,
            allow_seek=False,
        )
        self._update_status_text()

    def set_media_audio(self, loaded_audio: LoadedAudio, current_sec: float = 0.0) -> None:
        """Carrega áudio/vídeo na janela STFT, calculando o espectrograma completo."""
        was_media = self._is_media_mode
        self._is_media_mode = True
        self._loaded_audio = loaded_audio
        self._playhead_sec = max(0.0, float(current_sec))
        self.sample_rate = max(8000, int(loaded_audio.sample_rate))
        kind = "Vídeo" if loaded_audio.has_video else "Áudio"
        self._source_label = f"{kind}: {loaded_audio.path.name}"

        self._update_nyquist_label()
        self._apply_freq_mode()
        if not was_media:
            self._populate_time_options(is_media=True)

        self.setWindowTitle(f"Espectrograma STFT ({kind}) — {loaded_audio.path.name}")
        self._recompute_media_stft()

    def _recompute_media_stft(self) -> None:
        if self._loaded_audio is None:
            return
        stft = compute_stft_spectrogram(
            self._loaded_audio.pcm,
            self._loaded_audio.sample_rate,
            n_fft=self.n_fft,
            max_frames=1800,
        )
        self._media_stft = stft
        self._refresh_media_view(full_reset=True)

    def _media_time_bounds(self, duration: float) -> tuple[float, float]:
        win_sec = float(self.cmb_time_view.currentData() or 0.0)
        dur = max(0.05, float(duration))
        if win_sec <= 0.0 or win_sec >= dur:
            return 0.0, dur
        half = win_sec * 0.5
        t0 = max(0.0, min(self._playhead_sec - half, dur - win_sec))
        return t0, t0 + win_sec

    def _refresh_media_view(self, *, full_reset: bool = False) -> None:
        if self._media_stft is None or self._loaded_audio is None:
            return
        dur = max(self._loaded_audio.duration_sec, self._media_stft.duration_sec, 0.05)
        t_min, t_max = self._media_time_bounds(dur)
        if full_reset:
            self.plot.set_spectrogram(
                self._media_stft.times_sec,
                self._media_stft.freq_axis,
                self._media_stft.mag_dbfs,
                t_min=t_min,
                t_max=t_max,
                is_live=False,
                playhead_sec=self._playhead_sec,
                allow_seek=True,
            )
        else:
            self.plot.set_time_window_and_playhead(
                t_min=t_min,
                t_max=t_max,
                playhead_sec=self._playhead_sec,
            )
        self._update_status_text()

    def set_playhead_sec(self, current_sec: float) -> None:
        """Atualiza o cursor de reprodução sincronizado com áudio/vídeo."""
        if not self._is_media_mode or self._media_stft is None or self._loaded_audio is None:
            return
        self._playhead_sec = max(0.0, min(float(current_sec), self._loaded_audio.duration_sec))
        self._refresh_media_view(full_reset=False)

    def _update_status_text(self) -> None:
        df_hz = self.sample_rate / max(1, self.n_fft)
        if self._is_media_mode and self._media_stft is not None:
            dt_ms = (self._media_stft.hop_size / max(1.0, self._media_stft.sample_rate)) * 1e3
            self.lbl_info.setText(
                f"{self._source_label}  |  STFT N={self._media_stft.n_fft} · hop={self._media_stft.hop_size} "
                f"(df={df_hz:.1f} Hz, dt={dt_ms:.1f} ms) · {self._media_stft.n_frames} quadros"
            )
        else:
            self.lbl_info.setText(
                f"Ao Vivo: {self._source_label}  |  STFT N={self.n_fft} (df={df_hz:.1f} Hz)  |  "
                f"{self._live_buffer.count} quadros"
            )

    def showEvent(self, event) -> None:  # noqa: N802
        super().showEvent(event)
        self.visibility_changed.emit(True)

    def closeEvent(self, event) -> None:  # noqa: N802
        # Oculta sem destruir para reabrir rapidamente pelo botão principal
        event.ignore()
        self.hide()
        self.visibility_changed.emit(False)
