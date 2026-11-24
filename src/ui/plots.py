"""Widgets Qt6 QPainter de alta performance para osciloscópio e analisador FFT."""

from __future__ import annotations

import math
from typing import Optional
import numpy as np
from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QPainter,
    QPen,
    QPixmap,
    QPolygonF,
)
from PySide6.QtWidgets import QSizePolicy, QWidget


def _nice_ticks(vmin: float, vmax: float, target_count: int = 6) -> list[float]:
    """Gera marcações de eixo legíveis (passos 1, 2, 5 x 10^k)."""
    span = vmax - vmin
    if span <= 0 or not math.isfinite(span):
        return [vmin]
    raw_step = span / max(1, target_count)
    exp = math.floor(math.log10(raw_step))
    mag = 10.0 ** exp
    norm = raw_step / mag
    if norm < 1.5:
        step = 1.0 * mag
    elif norm < 3.5:
        step = 2.0 * mag
    elif norm < 7.5:
        step = 5.0 * mag
    else:
        step = 10.0 * mag

    first = math.ceil(vmin / step - 1e-9) * step
    ticks: list[float] = []
    val = first
    while val <= vmax + 1e-9 * step:
        ticks.append(0.0 if abs(val) < 1e-12 else val)
        val += step
    return ticks


def _format_freq_label(freq_hz: float) -> str:
    if freq_hz >= 1000.0:
        khz = freq_hz / 1000.0
        return f"{khz:.0f}k" if abs(khz - round(khz)) < 1e-6 else f"{khz:.1f}k"
    return f"{freq_hz:.0f}"


class WaveformPlotWidget(QWidget):
    """Gráfico em tempo real da forma de onda alinhada pelo trigger."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(0, 0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._t_ms = np.zeros(2, dtype=np.float64)
        self._y = np.zeros(2, dtype=np.float64)
        self._x_min_ms = 0.0
        self._x_max_ms = 35.0
        self._trig_level = 0.0
        self._is_clipping = False
        self._antialiasing = True
        self._show_title = True
        self._y_min = -1.08
        self._y_max = 1.08
        self._bg_cache: Optional[QPixmap] = None
        self._bg_cache_key: Optional[tuple] = None
        self._cached_plot_rect = QRectF()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(480, 260)

    def set_antialiasing(self, enabled: bool) -> None:
        self._antialiasing = bool(enabled)
        self.update()

    def set_show_title(self, show: bool) -> None:
        show_b = bool(show)
        if show_b != self._show_title:
            self._show_title = show_b
            self._bg_cache = None
            self.update()

    def set_data(
        self,
        t_ms: np.ndarray,
        y: np.ndarray,
        x_min_ms: float,
        x_max_ms: float,
        trig_level: float,
        is_clipping: bool = False,
    ) -> None:
        self._t_ms = t_ms
        self._y = y
        self._x_min_ms = float(x_min_ms)
        self._x_max_ms = max(float(x_max_ms), self._x_min_ms + 0.1)
        self._trig_level = float(trig_level)
        self._is_clipping = bool(is_clipping)
        self.update()

    def _ensure_background_cache(self, w: int, h: int, dpr: float) -> QRectF:
        key = (
            w,
            h,
            round(dpr, 2),
            round(self._x_min_ms, 4),
            round(self._x_max_ms, 4),
            self._show_title,
        )
        if self._bg_cache is not None and self._bg_cache_key == key:
            return self._cached_plot_rect

        compact = w < 460
        short_h = h < 195
        margin_l = 48 if compact else 60
        margin_r = 12 if compact else 18
        margin_t = (28 if compact else 32) if self._show_title else 10
        margin_b = 34 if compact else 40
        plot_rect = QRectF(
            margin_l,
            margin_t,
            max(10, w - margin_l - margin_r),
            max(10, h - margin_t - margin_b),
        )

        pix = QPixmap(max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))
        pix.setDevicePixelRatio(dpr)
        pix.fill(QColor("#FFFFFF"))

        bp = QPainter(pix)
        bp.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        # Borda do card e área interna
        bp.setPen(QPen(QColor("#D0D7E2"), 1.0))
        bp.drawRect(0, 0, w - 1, h - 1)
        bp.fillRect(plot_rect, QColor("#FAFBFD"))

        if self._show_title:
            title_font = QFont("Sans", 9 if compact else 10, QFont.Weight.Bold)
            bp.setFont(title_font)
            bp.setPen(QColor("#1A2332"))
            wave_title = (
                "Forma de Onda (Trigger Auto)"
                if compact
                else "Forma de Onda no Tempo (Alinhada por Trigger Auto)"
            )
            bp.drawText(
                QRectF(margin_l, 3, plot_rect.width(), margin_t - 6),
                Qt.AlignmentFlag.AlignCenter,
                wave_title,
            )

        def map_x(val_ms: float) -> float:
            frac = (val_ms - self._x_min_ms) / (self._x_max_ms - self._x_min_ms)
            return plot_rect.left() + frac * plot_rect.width()

        def map_y(val: float) -> float:
            frac = (val - self._y_min) / (self._y_max - self._y_min)
            return plot_rect.bottom() - frac * plot_rect.height()

        # Grade e ticks
        bp.setFont(QFont("Sans", 7 if compact else 8))
        grid_pen = QPen(QColor("#E3E8F0"), 1.0, Qt.PenStyle.SolidLine)
        axis_text_color = QColor("#4A5568")

        y_ticks = [-1.0, 0.0, 1.0] if short_h else [-1.0, -0.5, 0.0, 0.5, 1.0]
        for yt in y_ticks:
            py = map_y(yt)
            bp.setPen(QPen(QColor("#CBD5E1"), 1.0) if yt == 0.0 else grid_pen)
            bp.drawLine(QPointF(plot_rect.left(), py), QPointF(plot_rect.right(), py))
            bp.setPen(axis_text_color)
            bp.drawText(
                QRectF(4, py - 9, margin_l - 8, 18),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{yt:+.1f}",
            )

        x_ticks = _nice_ticks(
            self._x_min_ms,
            self._x_max_ms,
            target_count=4 if compact else 7,
        )
        last_tick_right = -1e9
        for xt in x_ticks:
            px = map_x(xt)
            if plot_rect.left() - 1 <= px <= plot_rect.right() + 1:
                bp.setPen(grid_pen)
                bp.drawLine(QPointF(px, plot_rect.top()), QPointF(px, plot_rect.bottom()))
                lbl = f"{xt:.1f}" if (self._x_max_ms - self._x_min_ms) < 10.0 else f"{xt:.0f}"
                if px - 20 > last_tick_right:
                    bp.setPen(axis_text_color)
                    bp.drawText(
                        QRectF(px - 24, plot_rect.bottom() + 3, 48, 15),
                        Qt.AlignmentFlag.AlignCenter,
                        lbl,
                    )
                    last_tick_right = px + 20

        # Rótulos dos eixos
        bp.setFont(QFont("Sans", 8, QFont.Weight.DemiBold))
        bp.setPen(QColor("#2D3748"))
        bp.drawText(
            QRectF(plot_rect.left(), h - 18, plot_rect.width(), 16),
            Qt.AlignmentFlag.AlignCenter,
            "Tempo (ms)" if compact else "Tempo após Trigger (ms)",
        )
        bp.save()
        bp.translate(12 if compact else 16, plot_rect.center().y())
        bp.rotate(-90)
        bp.drawText(
            QRectF(-plot_rect.height() / 2, -10, plot_rect.height(), 20),
            Qt.AlignmentFlag.AlignCenter,
            "Amplitude" if (compact or short_h) else "Amplitude Normalizada",
        )
        bp.restore()

        # Linhas estáticas de referência de saturação (+/- 1.0)
        bp.save()
        bp.setClipRect(plot_rect)
        bp.setPen(QPen(QColor("#F59E0B"), 1.0, Qt.PenStyle.DashLine))
        for bound in (-1.0, 1.0):
            py = map_y(bound)
            bp.drawLine(QPointF(plot_rect.left(), py), QPointF(plot_rect.right(), py))
        bp.restore()

        # Borda do gráfico
        bp.setPen(QPen(QColor("#94A3B8"), 1.0))
        bp.drawRect(plot_rect)
        bp.end()

        self._bg_cache = pix
        self._bg_cache_key = key
        self._cached_plot_rect = plot_rect
        return plot_rect

    def paintEvent(self, _event) -> None:  # noqa: N802
        w = self.width()
        h = self.height()
        if w <= 2 or h <= 2:
            return
        if w < 44 or h < 44:
            p = QPainter(self)
            p.fillRect(0, 0, w, h, QColor("#FFFFFF"))
            p.setPen(QPen(QColor("#D0D7E2"), 1.0))
            p.drawRect(0, 0, w - 1, h - 1)
            return
        dpr = float(self.devicePixelRatioF())
        plot_rect = self._ensure_background_cache(w, h, dpr)

        p = QPainter(self)
        if self._bg_cache is not None:
            p.drawPixmap(0, 0, self._bg_cache)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, self._antialiasing)

        def map_y(val: float) -> float:
            frac = (val - self._y_min) / (self._y_max - self._y_min)
            return plot_rect.bottom() - frac * plot_rect.height()

        # Recorta desenho dinâmico dentro da área de plotagem
        p.save()
        p.setClipRect(plot_rect)

        # Linha de nível de trigger
        trig_y = map_y(self._trig_level)
        p.setPen(QPen(QColor("#DC2626"), 1.1, Qt.PenStyle.DotLine))
        p.drawLine(QPointF(plot_rect.left(), trig_y), QPointF(plot_rect.right(), trig_y))

        # Traço da forma de onda (com decimação min/max vetorizada por coluna quando denso)
        if self._t_ms.size >= 2 and self._y.size == self._t_ms.size:
            i0 = int(np.searchsorted(self._t_ms, self._x_min_ms, side="left"))
            i1 = int(np.searchsorted(self._t_ms, self._x_max_ms, side="right"))
            i0 = max(0, i0 - 1)
            i1 = min(self._t_ms.size, i1 + 1)

            t_vis = self._t_ms[i0:i1]
            y_vis = self._y[i0:i1]

            if t_vis.size >= 2:
                x_scale = plot_rect.width() / (self._x_max_ms - self._x_min_ms)
                y_scale = plot_rect.height() / (self._y_max - self._y_min)
                px_arr = plot_rect.left() + (t_vis - self._x_min_ms) * x_scale
                py_arr = plot_rect.bottom() - (y_vis - self._y_min) * y_scale

                max_cols = max(200, int(plot_rect.width()))
                if px_arr.size > max_cols * 2:
                    edges = np.linspace(0, px_arr.size, max_cols + 1, dtype=np.int32)
                    starts = edges[:-1]
                    mins = np.minimum.reduceat(py_arr, starts)
                    maxs = np.maximum.reduceat(py_arr, starts)
                    xs = px_arr[starts]
                    pts = [
                        pt
                        for x_val, y_lo, y_hi in zip(xs.tolist(), mins.tolist(), maxs.tolist())
                        for pt in (QPointF(x_val, y_lo), QPointF(x_val, y_hi))
                    ]
                    poly = QPolygonF(pts)
                else:
                    poly = QPolygonF([QPointF(x, y) for x, y in zip(px_arr.tolist(), py_arr.tolist())])

                p.setPen(QPen(QColor("#0D4CD9"), 1.35))
                p.drawPolyline(poly)

        p.restore()

        # Legenda compacta no canto superior direito (oculta em cards muito estreitos/baixos)
        if plot_rect.width() >= 260 and plot_rect.height() >= 110:
            leg_w, leg_h = 148, 38
            leg_rect = QRectF(plot_rect.right() - leg_w - 8, plot_rect.top() + 8, leg_w, leg_h)
            p.fillRect(leg_rect, QColor(255, 255, 255, 225))
            p.setPen(QPen(QColor("#CBD5E1"), 1.0))
            p.drawRect(leg_rect)

            p.setFont(QFont("Sans", 8))
            p.setPen(QPen(QColor("#0D4CD9"), 2.0))
            p.drawLine(QPointF(leg_rect.left() + 8, leg_rect.top() + 12), QPointF(leg_rect.left() + 26, leg_rect.top() + 12))
            p.setPen(QColor("#1E293B"))
            p.drawText(QRectF(leg_rect.left() + 32, leg_rect.top() + 4, 112, 16), Qt.AlignmentFlag.AlignVCenter, "Sinal de Áudio")

            p.setPen(QPen(QColor("#DC2626"), 1.5, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(leg_rect.left() + 8, leg_rect.top() + 28), QPointF(leg_rect.left() + 26, leg_rect.top() + 28))
            p.setPen(QColor("#1E293B"))
            p.drawText(QRectF(leg_rect.left() + 32, leg_rect.top() + 20, 112, 16), Qt.AlignmentFlag.AlignVCenter, "Nível de Trigger")

        # Badge de Clipping
        if self._is_clipping:
            badge = QRectF(plot_rect.left() + 10, plot_rect.top() + 8, 76, 22)
            p.fillRect(badge, QColor("#DC2626"))
            p.setFont(QFont("Sans", 8, QFont.Weight.Bold))
            p.setPen(QColor("#FFFFFF"))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, "CLIPPING!")


class SpectrumPlotWidget(QWidget):
    """Gráfico em tempo real do espectro de magnitude FFT (dBFS), linear ou log."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(0, 0)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._freqs = np.array([0.0, 1.0], dtype=np.float64)
        self._mag_dbfs = np.array([-120.0, -120.0], dtype=np.float64)
        self._peak_hold_dbfs: Optional[np.ndarray] = None
        self._peak_freq = float("nan")
        self._peak_dbfs = float("nan")
        self._peak_label = ""
        self._fundamental_freq = float("nan")
        self._note_label = ""
        self._harmonic_freqs: Optional[np.ndarray] = None
        self._harmonic_dbfs: Optional[np.ndarray] = None
        self._show_peak = True
        self._show_note = True
        self._chord_notes: list[tuple[float, float, str]] = []
        self._chord_summary = ""
        self._antialiasing = True
        self._show_title = True
        self._f_min = 0.0
        self._f_max = 5000.0
        self._log_scale = False
        self._y_min = -120.0
        self._y_max = 5.0
        self._bg_cache: Optional[QPixmap] = None
        self._bg_cache_key: Optional[tuple] = None
        self._cached_plot_rect = QRectF()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(480, 260)

    def set_antialiasing(self, enabled: bool) -> None:
        self._antialiasing = bool(enabled)
        self.update()

    def set_show_title(self, show: bool) -> None:
        show_b = bool(show)
        if show_b != self._show_title:
            self._show_title = show_b
            self._bg_cache = None
            self.update()

    def set_data(
        self,
        freqs: np.ndarray,
        mag_dbfs: np.ndarray,
        f_min: float,
        f_max: float,
        log_scale: bool,
        peak_freq: float,
        peak_dbfs: float,
        peak_label: str = "",
        peak_hold_dbfs: Optional[np.ndarray] = None,
        fundamental_freq: float = float("nan"),
        note_label: str = "",
        harmonic_freqs: Optional[np.ndarray] = None,
        harmonic_dbfs: Optional[np.ndarray] = None,
        show_peak: bool = True,
        show_note: bool = True,
        chord_notes: Optional[list[tuple[float, float, str]]] = None,
        chord_summary: str = "",
    ) -> None:
        self._freqs = freqs
        self._mag_dbfs = mag_dbfs
        self._f_min = float(f_min)
        self._f_max = max(float(f_max), self._f_min + 10.0)
        self._log_scale = bool(log_scale)
        self._peak_freq = float(peak_freq)
        self._peak_dbfs = float(peak_dbfs)
        self._peak_label = peak_label
        self._peak_hold_dbfs = peak_hold_dbfs
        self._fundamental_freq = float(fundamental_freq)
        self._note_label = note_label
        self._harmonic_freqs = harmonic_freqs
        self._harmonic_dbfs = harmonic_dbfs
        self._show_peak = bool(show_peak)
        self._show_note = bool(show_note)
        self._chord_notes = list(chord_notes) if chord_notes else []
        self._chord_summary = chord_summary
        self.update()

    def _ensure_background_cache(self, w: int, h: int, dpr: float) -> QRectF:
        f_lo = max(20.0, self._f_min) if self._log_scale else max(0.0, self._f_min)
        f_hi = max(f_lo + 10.0, self._f_max)
        key = (
            w,
            h,
            round(dpr, 2),
            round(f_lo, 2),
            round(f_hi, 2),
            self._log_scale,
            self._show_title,
        )
        if self._bg_cache is not None and self._bg_cache_key == key:
            return self._cached_plot_rect

        compact = w < 460
        short_h = h < 195
        margin_l = 46 if compact else 56
        margin_r = 12 if compact else 18
        margin_t = (28 if compact else 32) if self._show_title else 10
        margin_b = 34 if compact else 40
        plot_rect = QRectF(
            margin_l,
            margin_t,
            max(10, w - margin_l - margin_r),
            max(10, h - margin_t - margin_b),
        )

        pix = QPixmap(max(1, int(round(w * dpr))), max(1, int(round(h * dpr))))
        pix.setDevicePixelRatio(dpr)
        pix.fill(QColor("#FFFFFF"))

        bp = QPainter(pix)
        bp.setRenderHint(QPainter.RenderHint.Antialiasing, False)

        bp.setPen(QPen(QColor("#D0D7E2"), 1.0))
        bp.drawRect(0, 0, w - 1, h - 1)
        bp.fillRect(plot_rect, QColor("#FAFBFD"))

        if self._show_title:
            bp.setFont(QFont("Sans", 9 if compact else 10, QFont.Weight.Bold))
            bp.setPen(QColor("#1A2332"))
            scale_tag = (
                "Log"
                if (compact and self._log_scale)
                else ("Linear" if compact else ("Escala Log" if self._log_scale else "Escala Linear"))
            )
            fft_title = (
                f"Espectro FFT (dBFS · {scale_tag})"
                if compact
                else f"Espectro de Magnitude FFT (dBFS · {scale_tag})"
            )
            bp.drawText(
                QRectF(margin_l, 3, plot_rect.width(), margin_t - 6),
                Qt.AlignmentFlag.AlignCenter,
                fft_title,
            )

        log_lo = math.log10(f_lo) if self._log_scale else 0.0
        log_hi = math.log10(f_hi) if self._log_scale else 1.0

        def map_x(freq: float) -> float:
            if self._log_scale:
                val = math.log10(max(freq, f_lo))
                frac = (val - log_lo) / max(1e-9, (log_hi - log_lo))
            else:
                frac = (freq - f_lo) / max(1e-9, (f_hi - f_lo))
            return plot_rect.left() + frac * plot_rect.width()

        def map_y(db_val: float) -> float:
            clamped = max(self._y_min, min(self._y_max, db_val))
            frac = (clamped - self._y_min) / (self._y_max - self._y_min)
            return plot_rect.bottom() - frac * plot_rect.height()

        # Grade e ticks
        bp.setFont(QFont("Sans", 7 if compact else 8))
        grid_pen = QPen(QColor("#E3E8F0"), 1.0)
        axis_text_color = QColor("#4A5568")

        y_ticks = (-120, -80, -40, 0) if short_h else (-120, -100, -80, -60, -40, -20, 0)
        for yt in y_ticks:
            py = map_y(float(yt))
            bp.setPen(QPen(QColor("#CBD5E1"), 1.0) if yt == 0 else grid_pen)
            bp.drawLine(QPointF(plot_rect.left(), py), QPointF(plot_rect.right(), py))
            bp.setPen(axis_text_color)
            bp.drawText(
                QRectF(4, py - 9, margin_l - 8, 18),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{yt}",
            )

        if self._log_scale:
            x_ticks = [
                f for f in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
                if f_lo <= f <= f_hi
            ]
        else:
            x_ticks = _nice_ticks(f_lo, f_hi, target_count=4 if compact else 6)

        fm_tick = bp.fontMetrics()
        last_tick_right = -1e9
        for xt in x_ticks:
            px = map_x(float(xt))
            if plot_rect.left() - 1 <= px <= plot_rect.right() + 1:
                bp.setPen(grid_pen)
                bp.drawLine(QPointF(px, plot_rect.top()), QPointF(px, plot_rect.bottom()))
                lbl = _format_freq_label(float(xt))
                half_w = max(14.0, fm_tick.horizontalAdvance(lbl) * 0.5 + 4.0)
                if px - half_w >= last_tick_right:
                    bp.setPen(axis_text_color)
                    bp.drawText(
                        QRectF(px - 26, plot_rect.bottom() + 3, 52, 15),
                        Qt.AlignmentFlag.AlignCenter,
                        lbl,
                    )
                    last_tick_right = px + half_w

        # Rótulos dos eixos
        bp.setFont(QFont("Sans", 8, QFont.Weight.DemiBold))
        bp.setPen(QColor("#2D3748"))
        bp.drawText(
            QRectF(plot_rect.left(), h - 18, plot_rect.width(), 16),
            Qt.AlignmentFlag.AlignCenter,
            "Frequência (Hz)",
        )
        bp.save()
        bp.translate(12 if compact else 16, plot_rect.center().y())
        bp.rotate(-90)
        bp.drawText(
            QRectF(-plot_rect.height() / 2, -10, plot_rect.height(), 20),
            Qt.AlignmentFlag.AlignCenter,
            "dBFS" if short_h else "Magnitude (dBFS)",
        )
        bp.restore()

        bp.setPen(QPen(QColor("#94A3B8"), 1.0))
        bp.drawRect(plot_rect)
        bp.end()

        self._bg_cache = pix
        self._bg_cache_key = key
        self._cached_plot_rect = plot_rect
        return plot_rect

    def paintEvent(self, _event) -> None:  # noqa: N802
        w = self.width()
        h = self.height()
        if w <= 2 or h <= 2:
            return
        if w < 44 or h < 44:
            p = QPainter(self)
            p.fillRect(0, 0, w, h, QColor("#FFFFFF"))
            p.setPen(QPen(QColor("#D0D7E2"), 1.0))
            p.drawRect(0, 0, w - 1, h - 1)
            return
        dpr = float(self.devicePixelRatioF())
        plot_rect = self._ensure_background_cache(w, h, dpr)

        p = QPainter(self)
        if self._bg_cache is not None:
            p.drawPixmap(0, 0, self._bg_cache)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, self._antialiasing)

        f_lo = max(20.0, self._f_min) if self._log_scale else max(0.0, self._f_min)
        f_hi = max(f_lo + 10.0, self._f_max)
        log_lo = math.log10(f_lo) if self._log_scale else 0.0
        log_hi = math.log10(f_hi) if self._log_scale else 1.0

        def map_x(freq: float) -> float:
            if self._log_scale:
                val = math.log10(max(freq, f_lo))
                frac = (val - log_lo) / max(1e-9, (log_hi - log_lo))
            else:
                frac = (freq - f_lo) / max(1e-9, (f_hi - f_lo))
            return plot_rect.left() + frac * plot_rect.width()

        def map_y(db_val: float) -> float:
            clamped = max(self._y_min, min(self._y_max, db_val))
            frac = (clamped - self._y_min) / (self._y_max - self._y_min)
            return plot_rect.bottom() - frac * plot_rect.height()

        # Helper para projetar espectro preservando picos por coluna de pixel
        def build_curve(freqs_arr: np.ndarray, mag_arr: np.ndarray) -> list[QPointF]:
            if freqs_arr.size < 2 or mag_arr.size != freqs_arr.size:
                return []
            mask = (freqs_arr >= f_lo) & (freqs_arr <= f_hi)
            if self._log_scale:
                mask &= freqs_arr > 0.0
            f_vis = freqs_arr[mask]
            m_vis = mag_arr[mask]
            if f_vis.size < 2:
                return []

            if self._log_scale:
                x_norm = (np.log10(f_vis) - log_lo) / max(1e-9, (log_hi - log_lo))
            else:
                x_norm = (f_vis - f_lo) / max(1e-9, (f_hi - f_lo))

            px_arr = plot_rect.left() + x_norm * plot_rect.width()
            m_clamped = np.clip(m_vis, self._y_min, self._y_max)
            py_arr = plot_rect.bottom() - ((m_clamped - self._y_min) / (self._y_max - self._y_min)) * plot_rect.height()

            n_cols = max(120, int(plot_rect.width()))
            if px_arr.size > n_cols * 2:
                # Mantém o valor MÁXIMO de dB (menor py na tela) por coluna de pixel
                col_idx = np.clip(
                    ((px_arr - plot_rect.left()) / max(1.0, plot_rect.width()) * (n_cols - 1)).astype(np.int32),
                    0,
                    n_cols - 1,
                )
                min_py = np.full(n_cols, plot_rect.bottom() + 10.0, dtype=np.float64)
                np.minimum.at(min_py, col_idx, py_arr)
                valid_cols = np.flatnonzero(min_py <= plot_rect.bottom() + 1.0)
                xs = plot_rect.left() + (valid_cols / max(1, n_cols - 1)) * plot_rect.width()
                return [QPointF(x, y) for x, y in zip(xs.tolist(), min_py[valid_cols].tolist())]

            return [QPointF(x, y) for x, y in zip(px_arr.tolist(), py_arr.tolist())]

        p.save()
        p.setClipRect(plot_rect)

        # Peak Hold opcional (âmbar tracejado)
        if self._peak_hold_dbfs is not None and self._peak_hold_dbfs.size == self._freqs.size:
            hold_pts = build_curve(self._freqs, self._peak_hold_dbfs)
            if len(hold_pts) >= 2:
                p.setPen(QPen(QColor(217, 119, 6, 175), 1.2, Qt.PenStyle.DashLine))
                p.drawPolyline(QPolygonF(hold_pts))

        # Curva principal + preenchimento translúcido em chamada única
        spec_pts = build_curve(self._freqs, self._mag_dbfs)
        if len(spec_pts) >= 2:
            fill_pts = [
                QPointF(spec_pts[0].x(), plot_rect.bottom()),
                *spec_pts,
                QPointF(spec_pts[-1].x(), plot_rect.bottom()),
            ]
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QBrush(QColor(13, 76, 217, 36)))
            p.drawPolygon(QPolygonF(fill_pts))

            p.setPen(QPen(QColor("#0D4CD9"), 1.35))
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.drawPolyline(QPolygonF(spec_pts))

        # Marcadores dos harmônicos detectados (esmeralda translúcido)
        has_fundamental = (
            self._show_note
            and math.isfinite(self._fundamental_freq)
            and f_lo <= self._fundamental_freq <= f_hi
        )
        if (
            self._show_note
            and self._harmonic_freqs is not None
            and self._harmonic_dbfs is not None
            and self._harmonic_freqs.size > 0
            and self._harmonic_freqs.size == self._harmonic_dbfs.size
        ):
            harm_line_pen = QPen(QColor(5, 150, 105, 85), 1.0, Qt.PenStyle.DotLine)
            harm_dot_pen = QPen(QColor("#059669"), 1.4)
            harm_dot_brush = QBrush(QColor("#D1FAE5"))
            for hf, hdb in zip(self._harmonic_freqs.tolist(), self._harmonic_dbfs.tolist()):
                if f_lo <= hf <= f_hi:
                    hx = map_x(hf)
                    hy = map_y(hdb)
                    p.setPen(harm_line_pen)
                    p.drawLine(QPointF(hx, hy), QPointF(hx, plot_rect.bottom()))
                    p.setPen(harm_dot_pen)
                    p.setBrush(harm_dot_brush)
                    p.drawEllipse(QPointF(hx, hy), 3.3, 3.3)

        # Marcador do pico dominante FFT (vermelho)
        has_peak = (
            self._show_peak
            and math.isfinite(self._peak_freq)
            and math.isfinite(self._peak_dbfs)
            and f_lo <= self._peak_freq <= f_hi
            and self._peak_dbfs > -95.0
        )
        peak_matches_f0 = (
            has_peak
            and has_fundamental
            and abs(self._peak_freq - self._fundamental_freq) <= max(2.0, 0.025 * self._fundamental_freq)
        )

        placed_pills: list[QRectF] = []

        def draw_pill(
            anchor_x: float,
            anchor_y: float,
            text: str,
            bg: QColor,
            avoid_overlap: bool = False,
            offset_x: float = 8.0,
        ) -> QRectF:
            p.setFont(QFont("Sans", 8, QFont.Weight.Bold))
            fm = p.fontMetrics()
            tw = fm.horizontalAdvance(text) + 12
            th = 20.0
            bx = anchor_x + offset_x
            if bx + tw > plot_rect.right() - 4:
                bx = anchor_x - tw - offset_x
            bx = max(plot_rect.left() + 4, bx)
            by = max(plot_rect.top() + 6, min(plot_rect.bottom() - th - 4, anchor_y - th - 4))
            pill = QRectF(bx, by, tw, th)

            if avoid_overlap and placed_pills:
                step = th + 3.0
                for _ in range(10):
                    if not any(pill.intersects(r) for r in placed_pills):
                        break
                    next_y = pill.top() + step
                    if next_y + th <= plot_rect.bottom() - 4:
                        pill.moveTop(next_y)
                    else:
                        break
                if any(pill.intersects(r) for r in placed_pills):
                    pill.moveTop(by)
                    for _ in range(10):
                        if not any(pill.intersects(r) for r in placed_pills):
                            break
                        prev_y = pill.top() - step
                        if prev_y >= plot_rect.top() + 6:
                            pill.moveTop(prev_y)
                        else:
                            break

            p.fillRect(pill, bg)
            p.setPen(QColor("#FFFFFF"))
            p.drawText(pill, Qt.AlignmentFlag.AlignCenter, text)
            placed_pills.append(pill)
            return pill

        # Resumo do acorde no canto superior esquerdo (quando modo Acordes ativo)
        if self._chord_summary:
            p.setFont(QFont("Sans", 8, QFont.Weight.Bold))
            fm = p.fontMetrics()
            sum_text = f"Acorde: {self._chord_summary}"
            max_tw = max(40.0, plot_rect.width() - 16)
            elided = fm.elidedText(sum_text, Qt.TextElideMode.ElideRight, int(max_tw - 14))
            tw = min(max_tw, fm.horizontalAdvance(elided) + 16)
            th = 22.0
            sum_pill = QRectF(plot_rect.left() + 8, plot_rect.top() + 8, tw, th)
            p.fillRect(sum_pill, QColor(91, 33, 182, 232))
            p.setPen(QColor("#FFFFFF"))
            p.drawText(sum_pill, Qt.AlignmentFlag.AlignCenter, elided)
            placed_pills.append(sum_pill)

        # Marcadores individuais de notas de acorde (violeta)
        if self._chord_notes:
            chord_line_pen = QPen(QColor(124, 58, 237, 170), 1.3, Qt.PenStyle.DashLine)
            chord_dot_pen = QPen(QColor("#7C3AED"), 1.6)
            chord_dot_brush = QBrush(QColor("#EDE9FE"))
            for cf, cdb, clabel in self._chord_notes:
                if math.isfinite(cf) and f_lo <= cf <= f_hi:
                    cx = map_x(cf)
                    cy = map_y(cdb) if math.isfinite(cdb) else (plot_rect.top() + 36)
                    p.setPen(chord_line_pen)
                    p.drawLine(QPointF(cx, plot_rect.top()), QPointF(cx, plot_rect.bottom()))
                    p.setPen(chord_dot_pen)
                    p.setBrush(chord_dot_brush)
                    p.drawEllipse(QPointF(cx, cy), 4.0, 4.0)
                    if clabel:
                        draw_pill(
                            cx,
                            cy,
                            clabel,
                            QColor(124, 58, 237, 230),
                            avoid_overlap=True,
                            offset_x=6.0,
                        )

        if has_peak:
            pk_x = map_x(self._peak_freq)
            pk_y = map_y(self._peak_dbfs)
            p.setPen(QPen(QColor("#DC2626"), 1.8))
            p.setBrush(QBrush(QColor("#FFFFFF")))
            p.drawEllipse(QPointF(pk_x, pk_y), 4.5, 4.5)

            if self._peak_label and not peak_matches_f0:
                draw_pill(
                    pk_x,
                    pk_y,
                    self._peak_label,
                    QColor(220, 38, 38, 215),
                    avoid_overlap=bool(self._chord_notes or self._chord_summary),
                )

        # Linha e badge da fundamental harmônica (nota musical monofônica)
        if has_fundamental:
            f0_x = map_x(self._fundamental_freq)
            p.setPen(QPen(QColor(5, 150, 105, 190), 1.4, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(f0_x, plot_rect.top()), QPointF(f0_x, plot_rect.bottom()))

            if self._note_label:
                if peak_matches_f0 and has_peak:
                    anchor_y = map_y(self._peak_dbfs)
                else:
                    anchor_y = plot_rect.top() + 28
                draw_pill(f0_x, anchor_y, self._note_label, QColor(5, 150, 105, 235))

        p.restore()

        p.setPen(QPen(QColor("#94A3B8"), 1.0))
        p.drawRect(plot_rect)
