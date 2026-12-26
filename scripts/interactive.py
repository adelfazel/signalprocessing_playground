"""Shared interaction helpers for the plotting scripts.

Plots stay fully interactive (matplotlib toolbar zoom/pan works as usual) and
additionally support selecting an x-axis range with two left clicks.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from matplotlib.artist import Artist
from matplotlib.axes import Axes
from matplotlib.backend_bases import MouseEvent
from matplotlib.figure import Figure

RangeCallback = Callable[[float, float], None]


class RangeSelector:
    """Select an x-axis range with two clicks.

    The first click highlights a point on the x-axis with a marker, a vertical
    line, and a value label. The second click completes the selection: the
    interval is shaded and ``on_select(x_min, x_max)`` is called. Selections
    are mirrored across all supplied axes (useful for stacked subplots).

    Clicking again after a completed selection clears it and starts a new one.
    Toolbar pan/zoom interactions are ignored by the selector.
    """

    def __init__(
        self,
        fig: Figure,
        axes: Sequence[Axes],
        *,
        on_select: RangeCallback | None = None,
        on_start: Callable[[], None] | None = None,
        unit: str = "s",
        precision: int = 3,
    ) -> None:
        self.fig = fig
        self.axes = list(axes)
        self.on_select = on_select
        self.on_start = on_start
        self.unit = unit
        self.precision = precision
        self._start: float | None = None
        self._artists: list[Artist] = []
        self.fig.canvas.mpl_connect("button_press_event", self._on_click)

    def _format(self, value: float) -> str:
        label = f"{value:.{self.precision}f}"
        return f"{label} {self.unit}".strip()

    def _clear(self) -> None:
        for artist in self._artists:
            artist.remove()
        self._artists.clear()

    def _mark(self, x: float) -> None:
        for ax in self.axes:
            self._artists.append(
                ax.axvline(
                    x,
                    color="tab:red",
                    linestyle="--",
                    linewidth=1,
                    alpha=0.7,
                    zorder=10,
                )
            )
            self._artists.append(
                ax.plot(
                    [x],
                    [0],
                    marker="o",
                    color="tab:red",
                    markersize=7,
                    transform=ax.get_xaxis_transform(),
                    clip_on=False,
                    zorder=11,
                )[0]
            )
        self._artists.append(
            self.axes[0].annotate(
                self._format(x),
                xy=(x, 0),
                xycoords=("data", "axes fraction"),
                xytext=(0, -18),
                textcoords="offset points",
                ha="center",
                va="top",
                fontsize=9,
                color="tab:red",
                zorder=12,
                annotation_clip=False,
            )
        )

    def _shade(self, x0: float, x1: float) -> None:
        for ax in self.axes:
            self._artists.append(
                ax.axvspan(x0, x1, color="tab:red", alpha=0.15, zorder=0)
            )

    def _on_click(self, event: MouseEvent) -> None:
        if event.button != 1 or event.xdata is None:
            return
        if event.inaxes not in self.axes:
            return
        toolbar = self.fig.canvas.toolbar
        if toolbar is not None and getattr(toolbar, "mode", False):
            return

        x = float(event.xdata)
        if self._start is None:
            if self.on_start is not None:
                self.on_start()
            self._clear()
            self._start = x
            self._mark(x)
            self.fig.canvas.draw_idle()
            print(f"Range start: {self._format(x)} (click a second point to finish)")
            return

        x0, x1 = sorted((self._start, x))
        self._clear()
        self._shade(x0, x1)
        self._mark(x0)
        self._mark(x1)
        self._start = None
        self.fig.canvas.draw_idle()
        print(f"Selected range: {self._format(x0)} to {self._format(x1)}")
        if self.on_select is not None:
            self.on_select(x0, x1)
