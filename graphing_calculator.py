"""Graphing Calculator (Tkinter + Matplotlib) + Basic Calculator
with Explicit (y=f(x), x=g(y), lines) & Implicit F(x,y)=0 plotting,
plus robust zero-contour fallback tolerance.
"""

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
_VALID_CHARS = re.compile(r"^[0-9a-zA-Z_.,()+\-*/^=\t ]*$")  # allow '='
_ALLOWED_NAMES = set(ALLOWED.keys()) | {'x', 'y'}
_NAME_TOKEN_RE = re.compile(r"\b[a-zA-Z_]\w*\b")

# -------- Normalization & evaluation helpers --------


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
    funcs = r'(?:sqrt|sin|cos|tan|pi|x|y|\()'
    # number|x|y|) followed by (|x|y|function|pi
    s = re.sub(r'(?:(?<=\d)|(?<=x)|(?<=y)|(?<=\)))\s*(?=(' + funcs + r'))', '*', s)
    # ) followed by number
    s = re.sub(r'(?<=\))\s*(?=\d)', '*', s)
    # number followed by x|y
    s = re.sub(r'(?<=\d)\s*(?=[xy])', '*', s)
    # x|y followed by number
    s = re.sub(r'(?<=[xy])\s*(?=\d)', '*', s)
    # pi followed by x|y|number|(
    s = re.sub(r'(?<=pi)\s*(?=(x|y|\(|\d))', '*', s)
    # NOTE: removed buggy rule that turned sin(x) into sin*(x)

    names = set(_NAME_TOKEN_RE.findall(s))
    unknown = [n for n in names if n not in _ALLOWED_NAMES]
    if unknown:
        raise ValueError(f"Unknown name(s): {', '.join(sorted(unknown))}")

    return s


def _contains_var(expr: str) -> bool:
    return bool(re.search(r'\b[xy]\b', expr))


def eval_expr(expr: str, x):
    s = _normalize_expr(expr)
    try:
        out = eval(s, {"__builtins__": {}}, {**ALLOWED, "x": x})
    except Exception as err:
        raise ValueError(f"Error in expression: {err}")
    return out


def _is_implicit(expr_text: str) -> bool:
    # Implicit if it contains '=' OR references y, unless it's clearly y=... explicit
    if '=' in expr_text:
        return True
    if re.search(r'\by\b', expr_text) and not re.match(r'^\s*y\s*=', expr_text):
        return True
    return False


def _split_equation(expr_text: str):
    # returns (lhs, rhs); if no '=', interpret as "expr = 0"
    if '=' in expr_text:
        parts = expr_text.split('=')
        if len(parts) != 2:
            raise ValueError("Only a single '=' is supported.")
        return parts[0].strip(), parts[1].strip()
    return expr_text.strip(), "0"


def eval_expr2D(expr_text: str, X, Y):
    # Build F(X,Y) = LHS - RHS
    lhs, rhs = _split_equation(expr_text)
    lhs_n = _normalize_expr(lhs)
    rhs_n = _normalize_expr(rhs)
    try:
        L = eval(lhs_n, {"__builtins__": {}}, {**ALLOWED, "x": X, "y": Y})
        R = eval(rhs_n, {"__builtins__": {}}, {**ALLOWED, "x": X, "y": Y})
    except Exception as err:
        raise ValueError(f"Error in implicit expression: {err}")
    return np.asarray(L, dtype=float) - np.asarray(R, dtype=float)


# -------- Parsing of special explicit forms --------

_y_eq_re = re.compile(r'^\s*y\s*=\s*(.+)$', re.IGNORECASE)
_x_eq_re = re.compile(r'^\s*x\s*=\s*(.+)$', re.IGNORECASE)


def _classify_equation(expr_text: str):
    """
    Returns a dict describing how to plot:
    - {'kind':'y_of_x', 'rhs': <expr in x>}
    - {'kind':'x_of_y', 'rhs': <expr in y>}
    - {'kind':'vline', 'x0': float}
    - {'kind':'hline', 'y0': float}
    - {'kind':'implicit'}
    """
    s = expr_text.strip()
    # y = ...
    m = _y_eq_re.match(s)
    if m:
        rhs = m.group(1).strip()
        try:
            val = float(_normalize_expr(rhs))
            return {'kind': 'hline', 'y0': val}
        except Exception:
            if re.search(r'\by\b', rhs):
                return {'kind': 'implicit'}
            return {'kind': 'y_of_x', 'rhs': rhs}

    # x = ...
    m = _x_eq_re.match(s)
    if m:
        rhs = m.group(1).strip()
        try:
            val = float(_normalize_expr(rhs))
            return {'kind': 'vline', 'x0': val}
        except Exception:
            if re.search(r'\bx\b', rhs):
                return {'kind': 'implicit'}
            return {'kind': 'x_of_y', 'rhs': rhs}

    if _is_implicit(s):
        return {'kind': 'implicit'}

    return {'kind': 'y_of_x', 'rhs': s}


# ====================== UI APP ======================

class GraphingCalculator(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Graphing Calculator")
        self.geometry("1120x780")
        self.minsize(1024, 680)
        self._replot_after = None
        self._init_style()
        self._build_ui()
        self.plot()

    # --- Styling ---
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

        style.configure("TI.TFrame", background=self.colors["bg"])
        style.configure("TI.Panel.TLabelframe", background=self.colors["panel"], foreground="#e6edf3")
        style.configure("TI.Panel.TLabelframe.Label", background=self.colors["panel"], foreground="#e6edf3")
        style.configure("TI.Panel.TFrame", background=self.colors["panel"])
        style.configure("TI.Status.TLabel", background="#111315", foreground="#9aa0a6", padding=(8, 4))

        style.configure("TI.TLabel", background=self.colors["panel"], foreground="#e6edf3")
        style.configure("TI.Small.TLabel", background=self.colors["panel"],
                        foreground="#c9d1d9", font=("Roboto Mono", 9))

        style.configure("TI.TEntry", fieldbackground="#0f1419", foreground="#e6edf3", bordercolor="#3a424b")
        style.map("TI.TEntry", fieldbackground=[("focus", "#0d1117")],
                  bordercolor=[("focus", self.colors["accent"])])

        style.configure("TI.TButton", background=self.colors["button_bg"],
                        foreground=self.colors["button_fg"], padding=6)
        style.map("TI.TButton", background=[("active", self.colors["button_active"])],
                  foreground=[("disabled", "#6b7280")])

        style.configure("TI.Primary.TButton", background=self.colors["accent"], foreground="#0b0f10", padding=6)
        style.map("TI.Primary.TButton", background=[("active", "#2ec88a")])

        style.configure("TI.Danger.TButton", background=self.colors["danger"], foreground="#ffffff", padding=6)
        style.map("TI.Danger.TButton", background=[("active", "#b3363f")])

        style.configure("TI.LCD.TLabel", background=self.colors["lcd_bg"], foreground=self.colors["lcd_fg"],
                        font=("JetBrains Mono", 14), padding=(10, 8))
        style.configure("TI.LCD.Small.TLabel", background=self.colors["lcd_bg"], foreground=self.colors["lcd_fg"],
                        font=("JetBrains Mono", 11), padding=(10, 6))

    # --- UI ---
    def _build_ui(self):
        root = ttk.Frame(self, style="TI.TFrame", padding=10)
        root.pack(fill=tk.BOTH, expand=True)

        # Left: Calculator
        left = ttk.Labelframe(root, text="Calculator", style="TI.Panel.TLabelframe", padding=10)
        left.pack(side=tk.LEFT, fill=tk.Y)

        lcd = ttk.Frame(left, style="TI.Panel.TFrame", padding=6)
        lcd.pack(fill=tk.X, pady=(0, 10))

        self.expr_var = tk.StringVar(value="x^2")
        self.expr_entry = ttk.Entry(lcd, textvariable=self.expr_var, width=36, style="TI.TEntry",
                                    font=("JetBrains Mono", 14))
        self.expr_entry.grid(row=0, column=0, columnspan=7, sticky="we", padx=(0, 8))
        lcd.columnconfigure(6, weight=1)

        self.lcd_expr = ttk.Label(lcd, text="Equation: y = x^2", style="TI.LCD.TLabel", anchor="w")
        self.lcd_expr.grid(row=1, column=0, columnspan=7, sticky="we", pady=(8, 0))

        quick = ttk.Frame(left, style="TI.Panel.TFrame")
        quick.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(quick, text="x =", style="TI.TLabel").grid(row=0, column=0, sticky="w")
        self.x0_var = tk.StringVar(value="0")
        ttk.Entry(quick, textvariable=self.x0_var, width=10,
                 style="TI.TEntry").grid(row=0, column=1, sticky="w", padx=(6, 10))
        ttk.Button(quick, text="Evaluate f(x)", style="TI.Primary.TButton", command=self.eval_at_point)\
            .grid(row=0, column=2, sticky="w")
        self.fx_label = ttk.Label(quick, text="f(x) = –", style="TI.LCD.Small.TLabel", anchor="w")
        self.fx_label.grid(row=1, column=0, columnspan=3, sticky="we", pady=(8, 0))

        # track last focused entry for keypad typing
        self._last_entry = self.expr_entry
        self.expr_entry.bind("<FocusIn>", lambda e: setattr(self, "_last_entry", self.expr_entry))
        self.basic_entry = None

        # Window controls
        dom = ttk.Labelframe(left, text="Window", style="TI.Panel.TLabelframe", padding=8)
        dom.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(dom, text="Xmin", style="TI.TLabel").grid(row=0, column=0, sticky="w")
        self.xmin_var = tk.StringVar(value="-10")
        ttk.Entry(dom, textvariable=self.xmin_var, width=8,
                 style="TI.TEntry").grid(row=0, column=1, sticky="w", padx=(6, 12))

        ttk.Label(dom, text="Xmax", style="TI.TLabel").grid(row=0, column=2, sticky="w")
        self.xmax_var = tk.StringVar(value="10")
        ttk.Entry(dom, textvariable=self.xmax_var, width=8,
                 style="TI.TEntry").grid(row=0, column=3, sticky="w", padx=(6, 12))

        ttk.Label(dom, text="Ymin", style="TI.TLabel").grid(row=1, column=0, sticky="w")
        self.ymin_var = tk.StringVar(value="-10")
        ttk.Entry(dom, textvariable=self.ymin_var, width=8,
                 style="TI.TEntry").grid(row=1, column=1, sticky="w", padx=(6, 12))

        ttk.Label(dom, text="Ymax", style="TI.TLabel").grid(row=1, column=2, sticky="w")
        self.ymax_var = tk.StringVar(value="10")
        ttk.Entry(dom, textvariable=self.ymax_var, width=8,
                 style="TI.TEntry").grid(row=1, column=3, sticky="w", padx=(6, 12))

        ttk.Label(dom, text="Samples", style="TI.TLabel").grid(row=0, column=4, sticky="e")
        self.samples_var = tk.StringVar(value="1000")
        ttk.Entry(dom, textvariable=self.samples_var, width=8,
                 style="TI.TEntry").grid(row=0, column=5, sticky="w", padx=(6, 12))

        ttk.Label(dom, text="Type", style="TI.TLabel").grid(row=1, column=4, sticky="e")
        self.plot_type = tk.StringVar(value="line")
        ttk.Combobox(dom, textvariable=self.plot_type, values=["line", "bar"], width=8, state="readonly")\
            .grid(row=1, column=5, sticky="w", padx=(6, 0))

        # Basic calculator
        basic = ttk.Labelframe(left, text="Basic Calculator", style="TI.Panel.TLabelframe", padding=8)
        basic.pack(fill=tk.X, pady=(0, 10))

        ttk.Label(basic, text="Expr", style="TI.TLabel").grid(row=0, column=0, sticky="w")
        self.basic_expr_var = tk.StringVar(value="2+2")
        self.basic_entry = ttk.Entry(basic, textvariable=self.basic_expr_var, width=18, style="TI.TEntry",
                                     font=("JetBrains Mono", 12))
        self.basic_entry.grid(row=0, column=1, sticky="we", padx=(6, 10))
        ttk.Button(basic, text="Enter", style="TI.Primary.TButton", command=self.eval_basic)\
            .grid(row=0, column=2, sticky="w")
        self.basic_out = ttk.Label(basic, text="Result = ", style="TI.LCD.Small.TLabel", anchor="w")
        self.basic_out.grid(row=1, column=0, columnspan=3, sticky="we", pady=(8, 0))
        basic.columnconfigure(1, weight=1)

        self.basic_entry.bind("<FocusIn>", lambda e: setattr(self, "_last_entry", self.basic_entry))

        # Actions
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
                    keypad, text=label, style=style, takefocus=False,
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
        status_bar = ttk.Label(self, textvariable=self.status, style="TI.Status.TLabel",
                               anchor="w", relief=tk.SUNKEN)
        status_bar.pack(side=tk.BOTTOM, fill=tk.X)

        # Events
        self.expr_entry.bind("<Return>", lambda _e: self.plot())
        self.expr_entry.bind("<KeyRelease>", self._on_expr_change)
        self.basic_entry.bind("<Return>", lambda _e: self.eval_basic())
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
        self.ax.set_ylabel("y", color="#e6edf3")
        self.ax.set_title("Equation", color="#e6edf3")
        # center axes
        self.ax.axhline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
        self.ax.axvline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])

    def _on_expr_change(self, _e=None):
        expr_text = (self.expr_entry.get() or "").strip()
        self.lcd_expr.config(text=f"Equation: {expr_text if expr_text else '–'}")
        if self._replot_after is not None:
            try:
                self.after_cancel(self._replot_after)
            except Exception:
                pass
        self._replot_after = self.after(500, self.plot)

    def _set_status_title(self, expr_text: str):
        title = expr_text.strip() if expr_text.strip() else '–'
        self.ax.set_title(title, color="#e6edf3")
        self.status.set("Ready")

    def _target_entry(self):
        return getattr(self, "_last_entry", self.expr_entry)

    def _replace_selection_or_insert(self, entry: ttk.Entry, text: str):
        try:
            sel_first = entry.index("sel.first")
            sel_last = entry.index("sel.last")
            entry.delete(sel_first, sel_last)
            idx = sel_first
        except tk.TclError:
            idx = entry.index(tk.INSERT)
        entry.insert(idx, text)
        entry.focus_set()

    def _delete_selection_or_backspace(self, entry: ttk.Entry):
        try:
            sel_first = entry.index("sel.first")
            sel_last = entry.index("sel.last")
            entry.delete(sel_first, sel_last)
            entry.focus_set()
            return
        except tk.TclError:
            pass
        idx = entry.index(tk.INSERT)
        if idx > 0:
            entry.delete(idx - 1)
        entry.focus_set()

    def on_keypad(self, token: str):
        entry = self._target_entry()

        if token in ("CLR", "clear"):
            entry.delete(0, tk.END)
            if entry is self.expr_entry:
                self.lcd_expr.config(text="Equation: –")
                self.plot()
                self.fx_label.config(text="f(x) = –")
            else:
                self.basic_out.config(text="Result = ")
            return

        if token == "DEL":
            self._delete_selection_or_backspace(entry)
            if entry is self.expr_entry:
                self.lcd_expr.config(text=f"Equation: {(self.expr_entry.get() or '').strip() or '–'}")
            return

        if token == "=":
            if entry is self.basic_entry:
                self.eval_basic()
            else:
                self.plot()
            return

        if token == "2nd":
            self.status.set("2nd: no alternate functions assigned")
            return

        text = "x**2" if token == "x^2" else token
        self._replace_selection_or_insert(entry, text)

        if entry is self.expr_entry:
            self.lcd_expr.config(text=f"Equation: {(self.expr_entry.get() or '').strip() or '–'}")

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
        self.lcd_expr.config(text=f"Equation: {expr if expr else '–'}")

        self._style_axes()

        if not expr:
            self._set_status_title(expr)
            self.canvas.draw()
            return

        # domain
        try:
            xmin, xmax, ymin, ymax, n = self._get_domain()
        except ValueError as err:
            messagebox.showerror("Domain Error", str(err))
            return

        # Decide plotting mode
        mode = _classify_equation(expr)

        try:
            if mode['kind'] == 'hline':
                y0 = float(mode['y0'])
                self.ax.hlines(y0, xmin, xmax, linewidth=2)
                self.ax.set_xlim(xmin, xmax)
                self.ax.set_ylim(ymin, ymax)
                self._set_status_title(expr)
                self.ax.axhline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
                self.ax.axvline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
                self.canvas.draw()
                self.status.set("Plotted horizontal line")
                return

            if mode['kind'] == 'vline':
                x0 = float(mode['x0'])
                self.ax.vlines(x0, ymin, ymax, linewidth=2)
                self.ax.set_xlim(xmin, xmax)
                self.ax.set_ylim(ymin, ymax)
                self._set_status_title(expr)
                self.ax.axhline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
                self.ax.axvline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
                self.canvas.draw()
                self.status.set("Plotted vertical line")
                return

            if mode['kind'] == 'y_of_x':
                rhs = mode['rhs']
                x = np.linspace(xmin, xmax, n)
                y = eval_expr(rhs, x)
                y = np.asarray(y, dtype=float)
                y[~np.isfinite(y)] = np.nan
                # avoid spikes
                dy = np.abs(np.diff(y))
                jump = dy > (ymax - ymin) * 0.8
                idx = np.where(jump)[0]
                y[idx] = np.nan
                y[idx + 1] = np.nan

                ptype = (self.plot_type.get() or "line").lower()
                if ptype == "bar":
                    width = (xmax - xmin) / max(n, 1)
                    self.ax.bar(x, y, width=width, align='center')
                else:
                    self.ax.plot(x, y)

                self.ax.set_xlim(xmin, xmax)
                self.ax.set_ylim(ymin, ymax)
                self._set_status_title(expr)
                self.ax.axhline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
                self.ax.axvline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
                self.canvas.draw()
                self.status.set("Plotted y = f(x)")
                return

            if mode['kind'] == 'x_of_y':
                rhs = mode['rhs']
                y = np.linspace(ymin, ymax, max(50, min(int(n), 200)))
                s = _normalize_expr(rhs)
                try:
                    xv = eval(s, {"__builtins__": {}}, {**ALLOWED, "y": y})
                except Exception as err:
                    raise ValueError(f"Error in x(y): {err}")
                xv = np.asarray(xv, dtype=float)
                xv[~np.isfinite(xv)] = np.nan
                self.ax.plot(xv, y)
                self.ax.set_xlim(xmin, xmax)
                self.ax.set_ylim(ymin, ymax)
                self._set_status_title(expr)
                self.ax.axhline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
                self.ax.axvline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
                self.canvas.draw()
                self.status.set("Plotted x = g(y)")
                return

            # implicit fallback with robust tolerance
            if mode['kind'] == 'implicit':
                n2 = max(200, min(int(n), 1200))  # denser mesh for wide windows
                x = np.linspace(xmin, xmax, n2)
                y = np.linspace(ymin, ymax, n2)
                X, Y = np.meshgrid(x, y)
                F = eval_expr2D(expr, X, Y)
                F = np.asarray(F, dtype=float)
                F[~np.isfinite(F)] = np.nan

                # Try exact zero contour first
                cs = self.ax.contour(X, Y, F, levels=[0])
                empty = (not cs.allsegs) or (len(cs.allsegs[0]) == 0)

                if empty:
                    # scale-aware tolerance band around zero
                    span = (xmax - xmin) + (ymax - ymin)
                    tol = 1e-6 * span
                    cs = self.ax.contour(X, Y, F, levels=[-tol, tol], linestyles="--")
                    all_empty = (not cs.allsegs) or all(len(seglist) == 0 for seglist in cs.allsegs)
                    if all_empty:
                        self.status.set("No visible implicit curve in the chosen window.")
                    else:
                        self.status.set(f"Plotted implicit curve (±{tol:g} band)")
                else:
                    self.status.set("Plotted implicit curve")

                self.ax.set_xlim(xmin, xmax)
                self.ax.set_ylim(ymin, ymax)
                self._set_status_title(expr)
                self.ax.axhline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
                self.ax.axvline(0, linewidth=1.5, alpha=0.8, color=self.colors["axis0"])
                self.canvas.draw()
                return

        except ValueError as err:
            self._set_status_title(expr)
            self.canvas.draw()
            self.status.set(f"Error: {err}")
            return

    def clear_plot(self):
        self.expr_var.set("")
        self._style_axes()
        self._set_status_title("")
        self.canvas.draw()
        self.status.set("Cleared")
        self.lcd_expr.config(text="Equation: –")
        self.fx_label.config(text="f(x) = –")

    def eval_at_point(self):
        expr = (self.expr_entry.get() or "").strip()
        x0_s = (self.x0_var.get().strip() or "0").replace(',', '.')
        try:
            x0 = float(x0_s)
        except ValueError:
            messagebox.showerror("Input Error", "x must be a number.")
            return
        # Evaluate only for explicit y=f(x)
        kind = _classify_equation(expr).get('kind')
        if kind == 'y_of_x':
            rhs = _classify_equation(expr)['rhs']
            try:
                fx = eval_expr(rhs, x0)
            except ValueError as err:
                messagebox.showerror("Expression Error", str(err))
                self.status.set(f"Error: {err}")
                return
            fx_arr = np.asarray(fx)
            fx_val = float(fx_arr.ravel()[0]) if fx_arr.size else float(fx)
            self.fx_label.config(text=f"f(x) = {fx_val:.10g}")
            self.status.set(f"Evaluated at x = {x0}")
        else:
            self.fx_label.config(text="f(x) = –")
            messagebox.showinfo("Evaluate f(x)", "Evaluation at a point is only for forms like 'y = f(x)'.")
            self.status.set("Ready")

    def eval_basic(self):
        expr = (self.basic_expr_var.get() or "").strip()
        if not expr:
            self.basic_out.config(text="Result = ")
            return
        if _contains_var(expr):
            messagebox.showerror("Basic Calculator", "Basic mode does not allow variables x or y.")
            return
        try:
            val = eval_expr(expr, 0)  # x is ignored; variables not allowed here
        except ValueError as err:
            messagebox.showerror("Basic Calculator", str(err))
            self.status.set(f"Error: {err}")
            return

        arr = np.asarray(val)
        if arr.size > 1:
            messagebox.showerror(
                "Basic Calculator",
                "Expression returned an array; use the graphing mode"
                " for variable-dependent functions.")
            return
        try:
            num = float(arr.ravel()[0]) if arr.size else float(val)
        except Exception:
            messagebox.showerror("Basic Calculator", "Result is not a number.")
            return

        self.basic_out.config(text=f"Result = {num:.10g}")
        self.status.set("Computed basic expression")


if __name__ == "__main__":
    app = GraphingCalculator()
    app.mainloop()
