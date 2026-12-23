"""Parse, classify and solve ordinary differential equations."""
from __future__ import annotations

import math
import re
from functools import lru_cache

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp

from calcsheet import Calculator, Field, InputError, Result

BLUE, RED, INK = "#0d6e8c", "#c4472b", "#17242d"
T = sp.Symbol("t", real=True)
FUNCTIONS = {n: getattr(sp, n) for n in ("sin", "cos", "tan", "exp", "log", "sqrt", "sinh", "cosh", "tanh", "atan")}
FUNCTIONS |= {"abs": sp.Abs, "pi": sp.pi, "e": sp.E}
MAX_STEPS = 200_000


def expression(text: str, symbols: dict[str, sp.Symbol]) -> sp.Expr:
    """Parse arithmetic only. Every name must be known, so no Python code can run."""
    text = text.replace("^", "**").strip()
    if not text or len(text) > 300 or not re.fullmatch(r"[\w\s+\-*/().]*", text, re.ASCII) or "__" in text:
        raise InputError("Use numbers, + - * / ^ ( ), t, y and functions such as sin, cos and exp.")
    allowed = FUNCTIONS | symbols
    for name in re.findall(r"(?<![\w.])[A-Za-z_]\w*|(?<=\.)[A-Za-z_]\w*", text):
        if name not in allowed:
            raise InputError(f"'{name}' is not a known name. Write products with *, for example 2*y.")
    try:
        result = sp.parse_expr(text, local_dict=allowed, global_dict={"Integer": sp.Integer, "Float": sp.Float, "Rational": sp.Rational, "__builtins__": {}})
        result = sp.sympify(result)
    except Exception:
        raise InputError(f"Cannot read '{text}'. Check brackets and operators.") from None
    if not isinstance(result, sp.Expr):
        raise InputError(f"'{text}' is not a formula.")
    return result


@lru_cache(maxsize=64)
def parse_ode(text: str):
    """Return (order, highest derivative as an expression, state symbols)."""
    if text.count("=") != 1:
        raise InputError("Write one equation with one = sign, for example y'' + 4*y = 0.")
    order = max((len(m) for m in re.findall(r"y('+)", text)), default=0)
    if not 1 <= order <= 4:
        raise InputError("The equation needs a derivative of y, from y' up to y''''.")
    state = [sp.Symbol(f"Y{i}", real=True) for i in range(order + 1)]
    marked = re.sub(r"\by('*)", lambda m: f"(Y{len(m.group(1))})", text)
    names = {s.name: s for s in state} | {"t": T}
    left, right = (expression(side, names) for side in marked.split("="))
    residual = sp.expand(left - right)
    top = state[-1]
    lead = sp.diff(residual, top)
    if lead == 0 or lead.has(top):
        raise InputError("The highest derivative must appear on its own, not inside a function or a power.")
    return order, sp.simplify(-(residual.subs(top, 0)) / lead), state[:-1]


def classify(order, rhs, state):
    linear = all(sp.simplify(sp.diff(rhs, a, b)) == 0 for a in state for b in state)
    coefficients = [sp.simplify(sp.diff(rhs, s)) for s in state] if linear else []
    constant = linear and not any(c.has(T) for c in coefficients)
    forcing = sp.simplify(rhs.subs({s: 0 for s in state}, simultaneous=True)) if linear else None
    return linear, constant, coefficients, forcing


@lru_cache(maxsize=64)
def exact(text: str, start: tuple[float, ...]):
    """Closed form for the families that solve quickly and reliably, otherwise None."""
    order, rhs, state = parse_ode(text)
    linear, constant, factors, forcing = classify(order, rhs, state)
    if constant and any(abs(float(c)) > 1000 for c in factors):      # SymPy can calculate for minutes with such big numbers
        return None
    simple = linear and constant and not forcing.has(sp.tan, sp.log, sp.Abs, sp.atan, sp.sqrt, sp.tanh)
    quadratic = order == 1 and not rhs.has(T) and rhs.is_polynomial(state[0]) and sp.degree(rhs, state[0]) <= 2
    if not (simple or quadratic):
        return None
    y = sp.Function("y")
    swap = {s: sp.diff(y(T), T, i) if i else y(T) for i, s in enumerate(state)}
    conditions = {(sp.diff(y(T), T, i).subs(T, 0) if i else y(0)): sp.nsimplify(v, rational=True) for i, v in enumerate(start)}
    try:
        solution = sp.dsolve(sp.Eq(sp.diff(y(T), T, order), sp.nsimplify(rhs, rational=True).subs(swap, simultaneous=True)), y(T), ics=conditions)
        solution = solution[0] if isinstance(solution, list) else solution
        if solution.lhs != y(T) or solution.rhs.has(sp.Integral):
            return None
        return sp.simplify(solution.rhs)
    except Exception:       # SymPy signals "cannot solve" with many exception types
        return None


def vector_field(rhs, state):
    f = sp.lambdify((T, *state), rhs, "numpy")
    return lambda t, y: np.array([*y[1:], f(t, *y)], float)


# --- one-step methods, written out on purpose ------------------------------

def euler(f, t, y, h):
    return y + h * f(t, y)


def heun(f, t, y, h):
    a = f(t, y)
    return y + h / 2 * (a + f(t + h, y + h * a))


def rk4(f, t, y, h):
    a = f(t, y)
    b = f(t + h / 2, y + h / 2 * a)
    c = f(t + h / 2, y + h / 2 * b)
    d = f(t + h, y + h * c)
    return y + h / 6 * (a + 2 * b + 2 * c + d)


METHODS = {"Runge-Kutta 4": (rk4, 4), "Heun": (heun, 2), "Euler": (euler, 1)}
AUTOMATIC = "Automatic steps"          # Radau of SciPy: an implicit method that chooses its own steps


def automatic(f, start, end, points):
    """For stiff equations, where one part changes much faster than the rest. Returns the solution and the number of steps."""
    t = np.linspace(0, end, points)
    with np.errstate(all="ignore"):
        sol = solve_ivp(f, (0, end), start, method="Radau", dense_output=True, rtol=1e-8, atol=1e-10)
    if not sol.success:
        raise InputError("No smooth solution exists over the whole time range.")
    return t, sol.sol(t).T, len(sol.t) - 1


def march(method, f, start, end, h):
    steps = max(1, math.ceil(end / h - 1e-9))
    if steps > MAX_STEPS:
        raise InputError(f"That needs {steps} steps. Use a larger step or a shorter time.")
    t = np.linspace(0, end, steps + 1)
    y = np.empty((steps + 1, len(start)))
    y[0] = start
    with np.errstate(all="ignore"):
        for i in range(steps):
            y[i + 1] = method(f, t[i], y[i], t[1])
            if not np.all(np.isfinite(y[i + 1])):
                raise InputError(f"The solution blows up near t = {t[i]:.3g}. Shorten the time or the step.")
    return t, y


def reference(f, start, end, t, stiff=False):
    with np.errstate(all="ignore"):
        sol = solve_ivp(f, (0, end), start, method="LSODA" if stiff else "DOP853", t_eval=t, rtol=1e-10, atol=1e-12)
    if not sol.success or sol.y.shape[1] != len(t):
        raise InputError("No smooth solution exists over the whole time range.")
    return sol.y.T


def numbers(text, count, what):
    try:
        values = tuple(float(v) for v in re.split(r"[,\s]+", text.strip()) if v)
    except ValueError:
        raise InputError(f"{what}: write numbers separated by commas.") from None
    if len(values) != count or not all(map(math.isfinite, values)):
        raise InputError(f"{what}: this equation needs {count} value{'s' if count > 1 else ''}: y(0)" + ", y'(0)" * (count > 1) + " ..." * (count > 2))
    return values


def solve(equation, start, end, h, method):
    equation = equation.strip()
    order, rhs, state = parse_ode(equation)
    y0 = numbers(start, order, "Initial values")
    linear, constant, coefficients, forcing = classify(order, rhs, state)
    f = vector_field(rhs, state)
    auto = method == AUTOMATIC
    t, y, steps = automatic(f, np.array(y0), end, 801) if auto else (*march(METHODS[method][0], f, np.array(y0), end, h), 0)
    steps = steps or len(t) - 1
    closed = exact(equation, y0)
    r = Result()
    kind = "linear, constant coefficients" if constant else "linear, variable coefficients" if linear else "nonlinear"
    r.step("Type", "", f"order {order}, {kind}" + (", homogeneous" if linear and forcing == 0 else ""))
    if constant:
        poly = [1.0] + [-float(c) for c in reversed(coefficients)]
        roots = np.roots(poly)
        r.step("Characteristic roots", "det(λI − A) = 0", ", ".join(f"{z.real:.4g}{z.imag:+.4g}i" if abs(z.imag) > 1e-9 else f"{z.real:.4g}" for z in roots))
        r.step("Stability", "real parts of the roots", "decays" if max(roots.real) < -1e-9 else "grows" if max(roots.real) > 1e-9 else "marginal")
        if order == 2 and -float(coefficients[0]) > 0:
            wn = math.sqrt(-float(coefficients[0]))
            r.step("Natural frequency", "ωₙ = √a₀", wn, "rad/s")
            r.step("Damping ratio", "ζ = a₁ / (2ωₙ)", -float(coefficients[1]) / 2 / wn)
    if closed is not None:
        r.step("Exact solution", "y(t)", str(closed).replace("**", "^"))
        with np.errstate(all="ignore"):
            truth = np.broadcast_to(np.real(np.asarray(sp.lambdify(T, closed, "numpy")(t), complex)), t.shape)
        if not np.all(np.isfinite(truth)):
            truth = reference(f, y0, end, t)[:, 0]
        source = "exact solution"
    else:
        truth, source = reference(f, y0, end, t, stiff=auto)[:, 0], f"high-accuracy solver ({'LSODA' if auto else 'DOP853'})"
    error = float(np.max(np.abs(y[:, 0] - truth)))
    r.step(f"y at t = {end:g}", f"{method}, {steps} steps", float(y[-1, 0]))
    r.step("Largest error", f"compared with the {source}", error)
    scale = max(1e-12, float(np.max(np.abs(truth))))
    if auto:
        r.notes.append("The step box is not used. Radau is an implicit method from SciPy. It makes small steps only where the solution changes fast.")
    r.check("Step is small enough", error <= 0.01 * scale, f"error is {100*error/scale:.2g} % of the largest value; the limit is 1 %")
    r.data = {"t": t, "y": y, "truth": truth, "exact": closed, "error": error}

    def plot(fig):
        axes = fig.subplots(1, 2, width_ratios=(3, 2)) if order > 1 else [fig.add_subplot()]
        axes[0].plot(t, truth, color=INK, lw=1.2, label=source.split(" (")[0].capitalize())
        axes[0].plot(t, y[:, 0], "--", color=RED, lw=2, label=method)
        axes[0].set(xlabel="t", ylabel="y")
        axes[0].legend()
        if order > 1:
            axes[1].plot(y[:, 0], y[:, 1], color=BLUE)
            axes[1].scatter([y[0, 0]], [y[0, 1]], color=RED, zorder=3)
            axes[1].set(xlabel="y", ylabel="y'", title="Phase portrait")
        for ax in axes:
            ax.grid(alpha=0.25)
    r.plot = plot
    return r


def slope_field(rhs_text, start, end, low, high):
    if high <= low:
        raise InputError("The top of the window must be above the bottom.")
    y = sp.Symbol("Y", real=True)
    f = sp.lambdify((T, y), expression(re.sub(r"\by\b", "Y", rhs_text), {"Y": y, "t": T}), "numpy")
    values = numbers(start, len([v for v in re.split(r"[,\s]+", start.strip()) if v]) or 1, "Starting values")
    r = Result()
    curves = []
    for y0 in values:
        def outside(_t, s):
            return (s[0] - (2 * low - high)) * ((2 * high - low) - s[0])
        outside.terminal = True
        with np.errstate(all="ignore"):
            sol = solve_ivp(lambda t, s: [float(f(t, s[0]))], (0, end), [y0], events=outside, rtol=1e-8, atol=1e-10, max_step=end / 200)
        curves.append((sol.t, sol.y[0]))
        r.step(f"From y(0) = {y0:g}", "y at the end of the curve", f"y({sol.t[-1]:.3g}) = {sol.y[0, -1]:.4g}")
    r.data = {"curves": curves}

    def plot(fig):
        ax = fig.add_subplot()
        tt, yy = np.meshgrid(np.linspace(0, end, 27), np.linspace(low, high, 21))
        with np.errstate(all="ignore"):
            s = np.broadcast_to(np.asarray(f(tt, yy), float), tt.shape)
        s = np.where(np.isfinite(s), s, 0)
        aspect = end / (high - low)
        n = np.hypot(1, s * aspect)
        ax.quiver(tt, yy, 1 / n, s * aspect / n, color="#8a979e", angles="uv", headwidth=0, headlength=0, headaxislength=0, width=0.002, pivot="mid")
        for t, v in curves:
            ax.plot(t, v, lw=2.5)
        ax.set(xlabel="t", ylabel="y", ylim=(low, high), xlim=(0, end))
    r.plot = plot
    return r


def convergence(equation, start, end):
    equation = equation.strip()
    order, rhs, state = parse_ode(equation)
    y0 = np.array(numbers(start, order, "Initial values"))
    f = vector_field(rhs, state)
    counts = np.array([80, 160, 320, 640, 1280])
    truth = reference(f, y0, end, np.linspace(0, end, counts[0] + 1))[:, 0]
    r = Result(data={})
    lines = {}
    for name, (method, expected) in METHODS.items():
        # Largest error over the shared times, so a lucky zero crossing cannot flatter a method.
        errors = np.array([np.abs(march(method, f, y0, end, end / n)[1][::n // counts[0], 0] - truth).max() for n in counts])
        lines[name] = errors
        usable = errors > 1e-9 * max(1, np.abs(truth).max())       # below this, rounding hides the order
        if usable.sum() >= 2:
            slope = -np.polyfit(np.log(counts[usable]), np.log(errors[usable]), 1)[0]
            r.step(f"{name}: measured order", f"theory says {expected}", float(slope))
            r.data[name] = float(slope)
        else:
            r.step(f"{name}: measured order", f"theory says {expected}", "error too small to measure")
    r.notes.append("Halving the step divides the error by about 2, 4 and 16 for orders 1, 2 and 4.")

    def plot(fig):
        ax = fig.add_subplot()
        for (name, errors), color in zip(lines.items(), (BLUE, INK, RED)):
            ax.loglog(end / counts, np.maximum(errors, 1e-16), "o-", color=color, label=name)
        ax.set(xlabel="Step size", ylabel="Largest error")
        ax.legend()
        ax.grid(alpha=0.25, which="both")
    r.plot = plot
    return r


F = Field
CALCULATORS = [
    Calculator("Solve an equation", "Solvers", "Type an equation in y and t. Get its type, the exact solution when one is found, and a numerical solution.",
               (F("equation", "Equation", default="y'' + 0.6*y' + 9*y = 2*cos(2*t)", kind="text"), F("start", "Initial values y(0), y'(0), ...", default="1, 0", kind="text"),
                F("end", "End time", "", 15, above=0), F("h", "Step", "", 0.05, above=0),
                F("method", "Method", default="Runge-Kutta 4", choices=(*METHODS, AUTOMATIC), kind="choice")), solve, "Boyce and DiPrima, Elementary Differential Equations."),
    Calculator("Slope field", "Pictures", "See where solutions of y' = f(t, y) go from several starting points.",
               (F("rhs_text", "y' =", default="y*(1 - y/4)", kind="text"), F("start", "Starting values", default="0.2, 1, 6", kind="text"),
                F("end", "End time", "", 8, above=0), F("low", "Window bottom", "", -1), F("high", "Window top", "", 7)), slope_field, "Direction fields for first-order equations."),
    Calculator("Compare methods", "Pictures", "Measure how fast Euler, Heun and Runge-Kutta 4 converge on your equation.",
               (F("equation", "Equation", default="y'' + 0.6*y' + 9*y = 2*cos(2*t)", kind="text"), F("start", "Initial values y(0), y'(0), ...", default="1, 0", kind="text"),
                F("end", "End time", "", 4, above=0)), convergence, "Order of accuracy of one-step methods."),
]
