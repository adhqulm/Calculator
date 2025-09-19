# flake8: noqa

"""Graphing Calculator (Tkinter + Matplotlib)"""

import re
import tkinter as tk
from tkinter import ttk, messagebox
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure

# --- Evaluation environment (minimal) ---
ALLOWED = {
    'sqrt': np.sqrt,
    'pi': np.pi,
    'sin': np.sin,
    'cos': np.cos,
    'tan': np.tan,
}
_VALID_CHARS = re.compile(r"^[0-9a-zA-Z_.,()+\-*/^ \t]*$")
_ALLOWED_NAMES = set(ALLOWED.keys()) | {'x'}
_NAME_TOKEN_RE = re.compile(r"\b[a-zA-Z_]\w*\b")


def _normalize_expr(expr: str) -> str:
    if not expr or not expr.strip():
        raise ValueError("Empty expression")
    s = expr.strip()
    # unicode operators
    s = (s.replace('\u2212', '-')
           .replace('\u2013', '-')
           .replace('\u2014', '-')
           .replace('\u00D7', '*')
           .replace('\u00F7', '/'))
    # caret to power
    s = s.replace('^', '**')
    # decimal comma to dot
    s = re.sub(r'(?<=\d),(?=\d)', '.', s)

    if not _VALID_CHARS.match(s):
        for ch in s:
            if not _VALID_CHARS.match(ch):
                raise ValueError(f"Unsupported character: {repr(ch)}")
        raise ValueError("Unsupported character in expression")

    # implicit multiplication:
    # number|x|) followed by (|x|function|pi
    funcs = r'(?:sqrt|sin|cos|tan|pi|x|\()'
    s = re.sub(r'(?:(?<=\d)|(?<=x)|(?<=\)))\s*(?=(' + funcs + r'))', '*', s)
    # ) followed by number
    s = re.sub(r'(?<=\))\s*(?=\d)', '*', s)
    # number followed by x
    s = re.sub(r'(?<=\d)\s*(?=x)', '*', s)
    # x followed by number
    s = re.sub(r'(?<=x)\s*(?=\d)', '*', s)
    # pi followed by x/number/(
    s = re.sub(r'(?<=pi)\s*(?=(x|\(|\d))', '*', s)
    # NOTE: removed buggy rule that turned sin(x) into sin*(x)

    names = set(_NAME_TOKEN_RE.findall(s))
    unknown = [n for n in names if n not in _ALLOWED_NAMES]
    if unknown:
        raise ValueError(f"Unknown name(s): {', '.join(sorted(unknown))}")

    return s


def eval_expr(expr: str, x):
    s = _normalize_expr(expr)
    try:
        out = eval(s, {"__builtins__": {}}, {**ALLOWED, "x": x})
    except Exception as err:
        raise ValueError(f"Error in expression: {err}")
    return out


class GraphingCalculator(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Graphing Calculator")
        self.geometry("1120x720")
        self.minsize(1024, 640)
        self._replot_after = None
        self._init_style()
        self._build_ui()
        self.plot()

    # --- TI styling ---
    def _init_style(self):
        try:
            style = ttk.Style(self)
            style.theme_use('clam')
        except Exception:
            style = ttk.Style(self)

        self.colors = {
            "bg": "#1a1d1f",
            "panel": "#23282d",
            "lcd_bg": "#0b2a1e",
            "lcd_fg": "#b9f6ca",
            "accent": "#3ddc97",
            "grid": "#9aa0a6",
            "button_bg": "#2b3137",
            "button_fg": "#e6edf3",
            "button_active": "#3a424b",
            "danger": "#d33f49",
            "ok": "#3fb950",
            "axis0": "#7bdff2",
        }

        self.configure(bg=self.colors["bg"])

        # Frames
        style.configure("TI.TFrame", background=self.colors["bg"])
        style.configure("TI.Panel.TLabelframe", background=self.colors["panel"], foreground="#e6edf3")
        style.configure("TI.Panel.TLabelframe.Label", background=self.colors["panel"], foreground="#e6edf3")
        style.configure("TI.Panel.TFrame", background=self.colors["panel"])
        style.configure("TI.Status.TLabel", background="#111315", foreground="#9aa0a6", padding=(8, 4))

        # Labels
        style.configure("TI.TLabel", background=self.colors["panel"], foreground="#e6edf3")
        style.configure("TI.Small.TLabel", background=self.colors["panel"], foreground="#c9d1d9", font=("Roboto Mono", 9))

        # Entries
        style.configure("TI.TEntry", fieldbackground="#0f1419", foreground="#e6edf3", bordercolor="#3a424b")
        style.map("TI.TEntry", fieldbackground=[("focus", "#0d1117")], bordercolor=[("focus", self.colors["accent"])])

        # Buttons
        style.configure("TI.TButton",
                        background=self.colors["button_bg"], foreground=self.colors["button_fg"],
                        padding=6)
        style.map("TI.TButton",
                  background=[("active", self.colors["button_active"])],
                  foreground=[("disabled", "#6b7280")])

        style.configure("TI.Primary.TButton",
                        background=self.colors["accent"], foreground="#0b0f10", padding=6)
        style.map("TI.Primary.TButton", background=[("active", "#2ec88a")])

        style.configure("TI.Danger.TButton",
                        background=self.colors["danger"], foreground="#ffffff", padding=6)
        style.map("TI.Danger.TButton", background=[("active", "#b3363f")])

        # LCD display
        style.configure("TI.LCD.TLabel",
                        background=self.colors["lcd_bg"],
                        foreground=self.colors["lcd_fg"],
                        font=("JetBrains Mono", 14),
                        padding=(10, 8))
        style.configure("TI.LCD.Small.TLabel",
                        background=self.colors["lcd_bg"],
                        foreground=self.colors["lcd_fg"],
                        font=("JetBrains Mono", 11),
                        padding=(10, 6))

    # --- UI ---
    def _build_ui(self):
        root = ttk.Frame(self, style="TI.TFrame", padding=10)
        root.pack(fill=tk.BOTH, expand=True)

        # Left: Calculator body
        left = ttk.Labelframe(root, text="Calculator", style="TI.Panel.TLabelframe", padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y)

        # LCD-like display
        lcd = ttk.Frame(left, style="TI.Panel.TFrame", padding=6)
        lcd.pack(fill=tk.X, pady=(0, 10))

        self.expr_var = tk.StringVar(value="x^2")
        self.expr_entry = ttk.Entry(lcd, textvariable=self.expr_var, width=36, style="TI.TEntry",
                                    font=("JetBrains Mono", 14))
        self.expr_entry.grid(row=0, column=0, columnspan=7, sticky="we", padx=(0, 8))
        lcd.columnconfigure(6, weight=1)

        # Big LCD label for equation preview
        self.lcd_expr = ttk.Label(lcd, text="f(x) = x^2", style="TI.LCD.TLabel", anchor="w")
        self.lcd_expr.grid(row=1, column=0, columnspan=7, sticky="we", pady=(8, 0))

        # Quick evaluate area
        quick = ttk.Frame(left, style="TI.Panel.TFrame")
        quick.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(quick, text="x =", style="TI.TLabel").grid(row=0, column=0, sticky="w")
        self.x0_var = tk.StringVar(value="0")
        ttk.Entry(quick, textvariable=self.x0_var, width=10, style="TI.TEntry").grid(row=0, column=1, sticky="w", padx=(6, 10))
        ttk.Button(quick, text="Evaluate f(x)", style="TI.Primary.TButton", command=self.eval_at_point)\
            .grid(row=0, column=2, sticky="w")
        self.fx_label = ttk.Label(quick, text="f(x) = –", style="TI.LCD.Small.TLabel", anchor="w")
        self.fx_label.grid(row=1, column=0, columnspan=3, sticky="we", pady=(8, 0))

        # Domain controls
        dom = ttk.Labelframe(left, text="Window", style="TI.Panel.TLabelframe", padding=8)
        dom.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(dom, text="Xmin", style="TI.TLabel").grid(row=0, column=0, sticky="w")
        self.xmin_var = tk.StringVar(value="-10")
        ttk.Entry(dom, textvariable=self.xmin_var, width=8, style="TI.TEntry").grid(row=0, column=1, sticky="w", padx=(6, 12))

        ttk.Label(dom, text="Xmax", style="TI.TLabel").grid(row=0, column=2, sticky="w")
        self.xmax_var = tk.StringVar(value="10")
        ttk.Entry(dom, textvariable=self.xmax_var, width=8, style="TI.TEntry").grid(row=0, column=3, sticky="w", padx=(6, 12))

        ttk.Label(dom, text="Ymin", style="TI.TLabel").grid(row=1, column=0, sticky="w")
        self.ymin_var = tk.StringVar(value="-10")
        ttk.Entry(dom, textvariable=self.ymin_var, width=8, style="TI.TEntry").grid(row=1, column=1, sticky="w", padx=(6, 12))

        ttk.Label(dom, text="Ymax", style="TI.TLabel").grid(row=1, column=2, sticky="w")
        self.ymax_var = tk.StringVar(value="10")
        ttk.Entry(dom, textvariable=self.ymax_var, width=8, style="TI.TEntry").grid(row=1, column=3, sticky="w", padx=(6, 12))

        ttk.Label(dom, text="Samples", style="TI.TLabel").grid(row=0, column=4, sticky="e")
        self.samples_var = tk.StringVar(value="1000")
        ttk.Entry(dom, textvariable=self.samples_var, width=8, style="TI.TEntry").grid(row=0, column=5, sticky="w", padx=(6, 12))

        ttk.Label(dom, text="Type", style="TI.TLabel").grid(row=1, column=4, sticky="e")
        self.plot_type = tk.StringVar(value="line")
        ttk.Combobox(dom, textvariable=self.plot_type, values=["line", "bar"], width=8, state="readonly")\
            .grid(row=1, column=5, sticky="w", padx=(6, 0))

        # Action buttons
        actions = ttk.Frame(left, style="TI.Panel.TFrame")
        actions.pack(fill=tk.X, pady=(0, 8))
        ttk.Button(actions, text="PLOT", style="TI.Primary.TButton", command=self.plot)\
            .grid(row=0, column=0, sticky="we", padx=(0, 6))
        ttk.Button(actions, text="CLEAR", style="TI.Danger.TButton", command=self.clear_plot)\
            .grid(row=0, column=1, sticky="we", padx=(6, 0))
        actions.columnconfigure(0, weight=1)
        actions.columnconfigure(1, weight=1)

        # Keypad
        keypad = ttk.Labelframe(left, text="Keypad", style="TI.Panel.TLabelframe", padding=8)
        keypad.pack(fill=tk.BOTH, expand=True)

        buttons = [
            ["2nd", "(", ")", "/", "DEL"],
            ["7", "8", "9", "*", "x"],
            ["4", "5", "6", "-", "pi"],
            ["1", "2", "3", "+", "sqrt("],
            ["0", ".", "^", "=", "x^2"],
            ["sin(", "cos(", "tan(", "CLR"]
        ]

        for r, row in enumerate(buttons):
            for c, label in enumerate(row):
                style = "TI.TButton"
                if label in ("PLOT", "=", "2nd"):
                    style = "TI.Primary.TButton"
                if label in ("DEL", "CLR"):
                    style = "TI.Danger.TButton"

                ttk.Button(
                    keypad, text=label, style=style,
                    command=lambda t=label: self.on_keypad(t)
                ).grid(row=r, column=c, padx=3, pady=3, sticky="nsew")

        for i in range(5):
            keypad.columnconfigure(i, weight=1)
        for i in range(len(buttons)):
            keypad.rowconfigure(i, weight=1)

        # Right: Plot area
        right = ttk.Labelframe(root, text="Graph", style="TI.Panel.TLabelframe", padding=8)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(6, 4), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self._style_axes()

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(side=tk.TOP, fill=tk.BOTH, expand=True)

        # Status bar
        self.status = tk.StringVar(value="Ready")
        status_bar = ttk.Label(self, textvariable=self.status, style="TI.Status.TLabel", anchor="w", relief=tk.SUNKEN)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        # Events
        self.expr_entry.bind("<Return>", lambda _e: self.plot())
        self.expr_entry.bind("<KeyRelease>", self._on_expr_change)
        self.bind("<Control-Return>", lambda _e: self.plot())
        self.bind("<F5>", lambda _e: self.plot())
        self.bind("<Escape>", lambda _e: self.clear_plot())

    def _style_axes(self):
        self.ax.clear()
        self.ax.set_facecolor("#0f1419")
        self.fig.patch.set_facecolor("#0f1419")
        self.ax.grid(True, linestyle=":", alpha=0.4, color=self.colors["grid"])
        self.ax.spines['bottom'].set_color("#c9d1d9")
        self.ax.spines['left'].set_color("#c9d1d9")
        self.ax.tick_params(colors="#c9d1d9")
        self.ax.set_xlabel("x", color="#e6edf3")
        self.ax.set_ylabel("f(x)", color="#e6edf3")
        self.ax.set_title("f(x)", color="#e6edf3")
        # center axes at x=0 and y=0 (plus shape)
        self.ax.axhline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
        self.ax.axvline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])

    def _on_expr_change(self, _e=None):
        expr_text = (self.expr_entry.get() or "").strip()
        self.lcd_expr.config(text=f"f(x) = {expr_text if expr_text else '–'}")

        if self._replot_after is not None:
            try:
                self.after_cancel(self._replot_after)
            except Exception:
                pass
        self._replot_after = self.after(500, self.plot)

    def _set_status_title(self, expr_text: str):
        self.ax.set_title(f"f(x) = {expr_text if expr_text.strip() else '–'}", color="#e6edf3")
        self.status.set("Ready")

    def on_keypad(self, token: str):
        entry = self.expr_entry
        if token in ("CLR", "clear"):
            self.expr_var.set("")
            self.lcd_expr.config(text="f(x) = –")
            self.fx_label.config(text="f(x) = –")
            self.plot()
            return
        if token == "DEL":
            idx = entry.index(tk.INSERT)
            if idx > 0:
                entry.delete(idx - 1)
            entry.focus_set()
            return
        if token == "=":
            self.plot()
            return
        if token == "2nd":
            self.status.set("2nd: no alternate functions assigned")
            return
        text = "x**2" if token == "x^2" else token
        idx = entry.index(tk.INSERT)
        entry.insert(idx, text)
        entry.focus_set()
        self.lcd_expr.config(text=f"f(x) = {(self.expr_entry.get() or '').strip() or '–'}")

    def _get_domain(self):
        xmin_s = (self.xmin_var.get().strip() or "-10").replace(',', '.')
        xmax_s = (self.xmax_var.get().strip() or "10").replace(',', '.')
        ymin_s = (self.ymin_var.get().strip() or "-10").replace(',', '.')
        ymax_s = (self.ymax_var.get().strip() or "10").replace(',', '.')
        samples_s = (self.samples_var.get().strip() or "1000").replace(',', '.')
        try:
            xmin = float(xmin_s)
            xmax = float(xmax_s)
            ymin = float(ymin_s)
            ymax = float(ymax_s)
            if xmin >= xmax:
                raise ValueError("x min must be < x max")
            if ymin >= ymax:
                raise ValueError("y min must be < y max")
            n = int(float(samples_s))
            if n < 10:
                raise ValueError("Samples must be >= 10")
            return xmin, xmax, ymin, ymax, n
        except Exception as err:
            raise ValueError(f"Domain error: {err}")

    def plot(self):
        expr = (self.expr_entry.get() or "").strip()
        self.lcd_expr.config(text=f"f(x) = {expr if expr else '–'}")

        self._style_axes()

        if not expr:
            self._set_status_title(expr)
            self.canvas.draw()
            return

        try:
            xmin, xmax, ymin, ymax, n = self._get_domain()
        except ValueError as err:
            messagebox.showerror("Domain Error", str(err))
            return

        x = np.linspace(xmin, xmax, n)
        try:
            y = eval_expr(expr, x)
        except ValueError as err:
            self._set_status_title(expr)
            self.canvas.draw()
            self.status.set(f"Error: {err}")
            return

        y = np.asarray(y, dtype=float)

        # 1) break at invalid values
        y[~np.isfinite(y)] = np.nan

        # 2) also break when values exceed the visible y-range so we don't draw
        #    straight vertical segments to the plot edges
        dy = np.abs(np.diff(y))
        jump = dy > (ymax - ymin) * 0.8
        idx = np.where(jump)[0]
        y[idx] = np.nan
        y[idx + 1] = np.nan

        self._set_status_title(expr)

        # draw the curve
        ptype = (self.plot_type.get() or "line").lower()
        if ptype == "bar":
            width = (xmax - xmin) / max(n, 1)
            self.ax.bar(x, y, width=width, align='center')
        else:
            self.ax.plot(x, y)

        # set limits first so vlines span full height
        self.ax.set_xlim(xmin, xmax)
        self.ax.set_ylim(ymin, ymax)

        # vertical asymptotes: where y becomes/ceases to be NaN
        nan_mask = np.isnan(y)
        edges = np.where(np.diff(nan_mask.astype(int)) != 0)[0]  # indices where mask flips

        if edges.size:
            # Pair consecutive edges: (start_of_nan, end_of_nan)
            if edges.size % 2 == 1:
                # odd edge count can happen at boundaries; drop the last
                edges = edges[:-1]
            pairs = edges.reshape(-1, 2)

            # Midpoint in x between the two boundaries of each NaN run
            left_mid  = (x[pairs[:, 0]] + x[pairs[:, 0] + 1]) / 2.0
            right_mid = (x[pairs[:, 1]] + x[pairs[:, 1] + 1]) / 2.0
            xv = (left_mid + right_mid) / 2.0

            # Draw a single dashed grey line per asymptote
            self.ax.vlines(xv, ymin, ymax, linestyles="--",
                           colors="gray", linewidth=1, zorder=0)

        # re-draw center axes after limits (to ensure visibility)
        self.ax.axhline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
        self.ax.axvline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])

        self.canvas.draw()
        self.status.set("Plotted successfully")

    def clear_plot(self):
        self.expr_var.set("")
        self._style_axes()
        self._set_status_title("")
        self.canvas.draw()
        self.status.set("Cleared")
        self.lcd_expr.config(text="f(x) = –")
        self.fx_label.config(text="f(x) = –")

    def eval_at_point(self):
        expr = (self.expr_entry.get() or "").strip()
        x0_s = (self.x0_var.get().strip() or "0").replace(',', '.')
        try:
            x0 = float(x0_s)
        except ValueError:
            messagebox.showerror("Input Error", "x must be a number.")
            return
        try:
            fx = eval_expr(expr, x0)
        except ValueError as err:
            messagebox.showerror("Expression Error", str(err))
            self.status.set(f"Error: {err}")
            return

        fx_arr = np.asarray(fx)
        fx_val = float(fx_arr.ravel()[0]) if fx_arr.size else float(fx)
        self.fx_label.config(text=f"f(x) = {fx_val:.10g}")
        self.status.set(f"Evaluated at x = {x0}")


if __name__ == "__main__":
    app = GraphingCalculator()
    app.mainloop()
