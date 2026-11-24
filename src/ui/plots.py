"""Widgets leves Qt6 QPainter para forma de onda e espectro FFT."""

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


def _nice_ticks(vmin: float, vmax: float, target_count: int = 5) -> list[float]:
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
    """Gráfico compacto em tempo real da forma de onda (alinhada por trigger)."""

    def __init__(self, parent: Optional[QWidget] = None, *, antialiasing: bool = False) -> None:
        super().__init__(parent)
        self.setMinimumSize(180, 100)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._t_ms = np.zeros(2, dtype=np.float64)
        self._y = np.zeros(2, dtype=np.float64)
        self._x_min_ms = 0.0
        self._x_max_ms = 35.0
        self._trig_level = 0.0
        self._is_clipping = False
        self._antialiasing = bool(antialiasing)
        self._y_min = -1.08
        self._y_max = 1.08
        self._bg_cache: Optional[QPixmap] = None
        self._bg_cache_key: Optional[tuple] = None
        self._cached_plot_rect = QRectF()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(460, 190)

    def set_antialiasing(self, enabled: bool) -> None:
        self._antialiasing = bool(enabled)
        self.update()

    def set_data(
        self,
        t_ms: np.ndarray,
        y: np.ndarray,
        x_min_ms: float,
        x_max_ms: float,
        trig_level: float = 0.0,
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
        key = (w, h, round(dpr, 2), round(self._x_min_ms, 3), round(self._x_max_ms, 3))
        if self._bg_cache is not None and self._bg_cache_key == key:
            return self._cached_plot_rect

        compact = w < 460
        short_h = h < 170
        margin_l = 44 if compact else 52
        margin_r = 10 if compact else 14
        margin_t = 22 if compact else 25
        margin_b = 28 if compact else 32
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

        bp.setFont(QFont("Sans", 9, QFont.Weight.Bold))
        bp.setPen(QColor("#1A2332"))
        bp.drawText(
            QRectF(margin_l, 2, plot_rect.width(), margin_t - 4),
            Qt.AlignmentFlag.AlignCenter,
            "Forma de Onda (Tempo)",
        )

        def map_x(val_ms: float) -> float:
            frac = (val_ms - self._x_min_ms) / (self._x_max_ms - self._x_min_ms)
            return plot_rect.left() + frac * plot_rect.width()

        def map_y(val: float) -> float:
            frac = (val - self._y_min) / (self._y_max - self._y_min)
            return plot_rect.bottom() - frac * plot_rect.height()

        bp.setFont(QFont("Sans", 7 if compact else 8))
        grid_pen = QPen(QColor("#E3E8F0"), 1.0)
        axis_text_color = QColor("#4A5568")

        y_ticks = (-1.0, 0.0, 1.0) if short_h else (-1.0, -0.5, 0.0, 0.5, 1.0)
        for yt in y_ticks:
            py = map_y(yt)
            bp.setPen(QPen(QColor("#CBD5E1"), 1.0) if yt == 0.0 else grid_pen)
            bp.drawLine(QPointF(plot_rect.left(), py), QPointF(plot_rect.right(), py))
            bp.setPen(axis_text_color)
            bp.drawText(
                QRectF(3, py - 8, margin_l - 7, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{yt:+.1f}",
            )

        x_ticks = _nice_ticks(self._x_min_ms, self._x_max_ms, target_count=4 if compact else 6)
        last_tick_right = -1e9
        for xt in x_ticks:
            px = map_x(xt)
            if plot_rect.left() - 1 <= px <= plot_rect.right() + 1:
                bp.setPen(grid_pen)
                bp.drawLine(QPointF(px, plot_rect.top()), QPointF(px, plot_rect.bottom()))
                lbl = f"{xt:.1f}" if (self._x_max_ms - self._x_min_ms) < 10.0 else f"{xt:.0f}"
                if px - 18 > last_tick_right:
                    bp.setPen(axis_text_color)
                    bp.drawText(
                        QRectF(px - 22, plot_rect.bottom() + 2, 44, 14),
                        Qt.AlignmentFlag.AlignCenter,
                        lbl,
                    )
                    last_tick_right = px + 18

        bp.setFont(QFont("Sans", 7 if compact else 8, QFont.Weight.DemiBold))
        bp.setPen(QColor("#2D3748"))
        bp.drawText(
            QRectF(plot_rect.left(), h - 15, plot_rect.width(), 14),
            Qt.AlignmentFlag.AlignCenter,
            "Tempo (ms)",
        )

        # Limites de saturação +/- 1.0
        bp.save()
        bp.setClipRect(plot_rect)
        bp.setPen(QPen(QColor("#F59E0B"), 1.0, Qt.PenStyle.DashLine))
        for bound in (-1.0, 1.0):
            py = map_y(bound)
            bp.drawLine(QPointF(plot_rect.left(), py), QPointF(plot_rect.right(), py))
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
        dpr = float(self.devicePixelRatioF())
        plot_rect = self._ensure_background_cache(w, h, dpr)

        p = QPainter(self)
        if self._bg_cache is not None:
            p.drawPixmap(0, 0, self._bg_cache)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, self._antialiasing)

        def map_y(val: float) -> float:
            frac = (val - self._y_min) / (self._y_max - self._y_min)
            return plot_rect.bottom() - frac * plot_rect.height()

        p.save()
        p.setClipRect(plot_rect)

        # Linha de nível de trigger
        trig_y = map_y(self._trig_level)
        p.setPen(QPen(QColor("#DC2626"), 1.0, Qt.PenStyle.DotLine))
        p.drawLine(QPointF(plot_rect.left(), trig_y), QPointF(plot_rect.right(), trig_y))

        # Curva da forma de onda (decimação min/max vetorizada quando densa)
        if self._t_ms.size >= 2 and self._y.size == self._t_ms.size:
            i0 = max(0, int(np.searchsorted(self._t_ms, self._x_min_ms, side="left")) - 1)
            i1 = min(self._t_ms.size, int(np.searchsorted(self._t_ms, self._x_max_ms, side="right")) + 1)
            t_vis = self._t_ms[i0:i1]
            y_vis = self._y[i0:i1]

            if t_vis.size >= 2:
                x_scale = plot_rect.width() / (self._x_max_ms - self._x_min_ms)
                y_scale = plot_rect.height() / (self._y_max - self._y_min)
                px_arr = plot_rect.left() + (t_vis - self._x_min_ms) * x_scale
                py_arr = plot_rect.bottom() - (y_vis - self._y_min) * y_scale

                max_cols = max(160, int(plot_rect.width()))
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

                p.setPen(QPen(QColor("#0D4CD9"), 1.3))
                p.drawPolyline(poly)

        p.restore()

        if self._is_clipping:
            badge = QRectF(plot_rect.left() + 8, plot_rect.top() + 6, 72, 20)
            p.fillRect(badge, QColor("#DC2626"))
            p.setFont(QFont("Sans", 8, QFont.Weight.Bold))
            p.setPen(QColor("#FFFFFF"))
            p.drawText(badge, Qt.AlignmentFlag.AlignCenter, "CLIPPING!")


class SpectrumPlotWidget(QWidget):
    """Gráfico compacto em tempo real do espectro FFT (dBFS) com marcação de pico."""

    def __init__(self, parent: Optional[QWidget] = None, *, antialiasing: bool = False) -> None:
        super().__init__(parent)
        self.setMinimumSize(180, 110)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self._freqs = np.array([0.0, 1.0], dtype=np.float64)
        self._mag_dbfs = np.array([-120.0, -120.0], dtype=np.float64)
        self._peak_freq = float("nan")
        self._peak_dbfs = float("nan")
        self._peak_label = ""
        self._show_peak = True
        self._antialiasing = bool(antialiasing)
        self._f_min = 0.0
        self._f_max = 5000.0
        self._log_scale = False
        self._y_min = -120.0
        self._y_max = 5.0
        self._bg_cache: Optional[QPixmap] = None
        self._bg_cache_key: Optional[tuple] = None
        self._cached_plot_rect = QRectF()

    def sizeHint(self) -> QSize:  # noqa: N802
        return QSize(460, 220)

    def set_antialiasing(self, enabled: bool) -> None:
        self._antialiasing = bool(enabled)
        self.update()

    def set_data(
        self,
        freqs: np.ndarray,
        mag_dbfs: np.ndarray,
        f_min: float,
        f_max: float,
        log_scale: bool,
        peak_freq: float = float("nan"),
        peak_dbfs: float = float("nan"),
        peak_label: str = "",
        show_peak: bool = True,
    ) -> None:
        self._freqs = freqs
        self._mag_dbfs = mag_dbfs
        self._f_min = float(f_min)
        self._f_max = max(float(f_max), self._f_min + 10.0)
        self._log_scale = bool(log_scale)
        self._peak_freq = float(peak_freq)
        self._peak_dbfs = float(peak_dbfs)
        self._peak_label = peak_label
        self._show_peak = bool(show_peak)
        self.update()

    def _ensure_background_cache(self, w: int, h: int, dpr: float) -> QRectF:
        f_lo = max(20.0, self._f_min) if self._log_scale else max(0.0, self._f_min)
        f_hi = max(f_lo + 10.0, self._f_max)
        key = (w, h, round(dpr, 2), round(f_lo, 2), round(f_hi, 2), self._log_scale)
        if self._bg_cache is not None and self._bg_cache_key == key:
            return self._cached_plot_rect

        compact = w < 460
        short_h = h < 170
        margin_l = 44 if compact else 52
        margin_r = 10 if compact else 14
        margin_t = 22 if compact else 25
        margin_b = 28 if compact else 32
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

        bp.setFont(QFont("Sans", 9, QFont.Weight.Bold))
        bp.setPen(QColor("#1A2332"))
        scale_tag = "Log" if self._log_scale else "Linear"
        bp.drawText(
            QRectF(margin_l, 2, plot_rect.width(), margin_t - 4),
            Qt.AlignmentFlag.AlignCenter,
            f"Espectro FFT (dBFS · {scale_tag})",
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
                QRectF(3, py - 8, margin_l - 7, 16),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                f"{yt}",
            )

        if self._log_scale:
            x_ticks = [
                f
                for f in (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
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
                half_w = max(13.0, fm_tick.horizontalAdvance(lbl) * 0.5 + 3.0)
                if px - half_w >= last_tick_right:
                    bp.setPen(axis_text_color)
                    bp.drawText(
                        QRectF(px - 24, plot_rect.bottom() + 2, 48, 14),
                        Qt.AlignmentFlag.AlignCenter,
                        lbl,
                    )
                    last_tick_right = px + half_w

        bp.setFont(QFont("Sans", 7 if compact else 8, QFont.Weight.DemiBold))
        bp.setPen(QColor("#2D3748"))
        bp.drawText(
            QRectF(plot_rect.left(), h - 15, plot_rect.width(), 14),
            Qt.AlignmentFlag.AlignCenter,
            "Frequência (Hz)",
        )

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

        p.save()
        p.setClipRect(plot_rect)

        # Curva principal FFT (preserva picos por coluna quando denso)
        if self._freqs.size >= 2 and self._mag_dbfs.size == self._freqs.size:
            mask = (self._freqs >= f_lo) & (self._freqs <= f_hi)
            if self._log_scale:
                mask &= self._freqs > 0.0
            f_vis = self._freqs[mask]
            m_vis = self._mag_dbfs[mask]

            if f_vis.size >= 2:
                if self._log_scale:
                    x_norm = (np.log10(f_vis) - log_lo) / max(1e-9, (log_hi - log_lo))
                else:
                    x_norm = (f_vis - f_lo) / max(1e-9, (f_hi - f_lo))

                px_arr = plot_rect.left() + x_norm * plot_rect.width()
                m_clamped = np.clip(m_vis, self._y_min, self._y_max)
                py_arr = plot_rect.bottom() - ((m_clamped - self._y_min) / (self._y_max - self._y_min)) * plot_rect.height()

                n_cols = max(120, int(plot_rect.width()))
                if px_arr.size > n_cols * 2:
                    col_idx = np.clip(
                        ((px_arr - plot_rect.left()) / max(1.0, plot_rect.width()) * (n_cols - 1)).astype(np.int32),
                        0,
                        n_cols - 1,
                    )
                    min_py = np.full(n_cols, plot_rect.bottom() + 10.0, dtype=np.float64)
                    np.minimum.at(min_py, col_idx, py_arr)
                    valid_cols = np.flatnonzero(min_py <= plot_rect.bottom() + 1.0)
                    xs = plot_rect.left() + (valid_cols / max(1, n_cols - 1)) * plot_rect.width()
                    spec_pts = [QPointF(x, y) for x, y in zip(xs.tolist(), min_py[valid_cols].tolist())]
                else:
                    spec_pts = [QPointF(x, y) for x, y in zip(px_arr.tolist(), py_arr.tolist())]

                if len(spec_pts) >= 2:
                    fill_pts = [
                        QPointF(spec_pts[0].x(), plot_rect.bottom()),
                        *spec_pts,
                        QPointF(spec_pts[-1].x(), plot_rect.bottom()),
                    ]
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QBrush(QColor(13, 76, 217, 36)))
                    p.drawPolygon(QPolygonF(fill_pts))

                    p.setPen(QPen(QColor("#0D4CD9"), 1.3))
                    p.setBrush(Qt.BrushStyle.NoBrush)
                    p.drawPolyline(QPolygonF(spec_pts))

        # Marcador do pico dominante FFT (quando ativado)
        if (
            self._show_peak
            and math.isfinite(self._peak_freq)
            and math.isfinite(self._peak_dbfs)
            and f_lo <= self._peak_freq <= f_hi
            and self._peak_dbfs > -95.0
        ):
            pk_x = map_x(self._peak_freq)
            pk_y = map_y(self._peak_dbfs)
            p.setPen(QPen(QColor(220, 38, 38, 120), 1.0, Qt.PenStyle.DashLine))
            p.drawLine(QPointF(pk_x, pk_y), QPointF(pk_x, plot_rect.bottom()))
            p.setPen(QPen(QColor("#DC2626"), 1.8))
            p.setBrush(QBrush(QColor("#FFFFFF")))
            p.drawEllipse(QPointF(pk_x, pk_y), 4.0, 4.0)

            if self._peak_label:
                p.setFont(QFont("Sans", 8, QFont.Weight.Bold))
                fm = p.fontMetrics()
                tw = fm.horizontalAdvance(self._peak_label) + 12
                th = 19.0
                bx = pk_x + 8.0
                if bx + tw > plot_rect.right() - 4:
                    bx = pk_x - tw - 8.0
                bx = max(plot_rect.left() + 4, bx)
                by = max(plot_rect.top() + 5, min(plot_rect.bottom() - th - 4, pk_y - th - 4))
                pill = QRectF(bx, by, tw, th)
                p.fillRect(pill, QColor(220, 38, 38, 220))
                p.setPen(QColor("#FFFFFF"))
                p.drawText(pill, Qt.AlignmentFlag.AlignCenter, self._peak_label)

        p.restore()
        p.setPen(QPen(QColor("#94A3B8"), 1.0))
        p.drawRect(plot_rect)
