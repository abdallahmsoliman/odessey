"""Parse, classify and solve ordinary differential equations."""
from __future__ import annotations

import math
import re
import warnings
from functools import lru_cache

import numpy as np
import sympy as sp
from scipy.integrate import solve_ivp
from scipy.optimize import fsolve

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


def numbers(text, count, what, names=()):
    try:
        values = tuple(float(v) for v in re.split(r"[,\s]+", text.strip()) if v)
    except ValueError:
        raise InputError(f"{what}: write numbers separated by commas.") from None
    if names and len(values) != count:
        raise InputError(f"{what}: write one number for each of {', '.join(names)}.")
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


def parse_system(text):
    """Lines such as `x' = a*x - y` and `a = 1.5`. Returns the names and one formula for each."""
    rates, numbers_ = {}, {}
    for number, line in enumerate(text.splitlines(), 1):
        line = line.split("#")[0].strip()
        if not line:
            continue
        m = re.fullmatch(r"([A-Za-z]\w*)\s*('?)\s*=\s*([^=]+)", line, re.ASCII)
        if not m:
            raise InputError(f"Line {number}: write x' = ... for an equation, or a = 2 for a number.")
        name, dash, value = m.groups()
        if name == "t" or name in FUNCTIONS or name in rates or name in numbers_:
            raise InputError(f"Line {number}: the name '{name}' is already used.")
        if dash:
            rates[name] = value
        else:
            try:
                numbers_[name] = float(value)
            except ValueError:
                raise InputError(f"Line {number}: '{value.strip()}' is not a number.") from None
    if not 1 <= len(rates) <= 6:
        raise InputError("Write from 1 to 6 equations, for example x' = y.")
    state = {n: sp.Symbol(f"S_{n}", real=True) for n in rates}
    constants = {n: sp.Symbol(f"C_{n}", real=True) for n in numbers_}
    swap = {constants[n]: sp.Float(v) for n, v in numbers_.items()}
    return list(rates), list(state.values()), [expression(v, state | constants | {"t": T}).subs(swap) for v in rates.values()]


def resting_points(f, jacobian, path):
    """Places where nothing changes, near the path, and what happens around them."""
    low, high = path.min(axis=0), path.max(axis=0)
    size, found = np.maximum(high - low, 1e-6), []
    starts = [path[0], path[-1], path.mean(axis=0), np.zeros(path.shape[1]), *path[:: max(1, len(path) // 12)]]
    for start in starts:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            point, info, ok, _ = fsolve(lambda y: f(0.0, y), start, full_output=True, xtol=1e-11)
        if ok != 1 or not np.all(np.isfinite(point)) or np.abs(info["fvec"]).max() > 1e-7 or np.any(point < low - 3 * size) or np.any(point > high + 3 * size):
            continue
        if any(np.all(np.abs(point - p) < 1e-4 * size) for p, _ in found):
            continue
        roots = np.linalg.eigvals(jacobian(point))
        real, turning = roots.real, np.abs(roots.imag).max() > 1e-7
        near = 1e-7 * max(1, np.abs(roots).max())
        word = ("spirals in" if turning else "pulls in") if real.max() < -near else ("spirals out" if turning else "pushes away") if real.min() > near else "saddle" if real.max() > near and real.min() < -near else "circles around" if turning else "not clear"
        found.append((point, word))
    return sorted(found, key=lambda p: tuple(p[0]))[:4]


def system(equations, start, end):
    names, state, formulas = parse_system(equations)
    count = len(names)
    y0 = np.array(numbers(start, count, "Starting values", names))
    fast = sp.lambdify((T, *state), formulas, "numpy")
    f = lambda t, y: np.array(fast(t, *y), float)
    t = np.linspace(0, end, 1500)
    answers, sizes = {}, {}
    for method in ("DOP853", "Radau"):
        calls = [0]

        def limited(at, y):
            calls[0] += 1
            if calls[0] > 60_000:
                raise InputError("This system needs too many steps. Shorten the time.")
            return f(at, y)
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                sol = solve_ivp(limited, (0, end), y0, method=method, dense_output=True, rtol=1e-8, atol=1e-10)
            except InputError:
                if method == "DOP853" or answers:   # one of the two is enough for an answer, but not for the check
                    continue
                raise
            except (ValueError, np.linalg.LinAlgError):
                raise InputError("No smooth solution exists over the whole time range.") from None
        if not sol.success or not np.all(np.isfinite(sol.y)):
            raise InputError(f"The solution blows up near t = {sol.t[-1]:.3g}. Shorten the time or the step.")
        answers[method], sizes[method] = sol.sol(t).T, len(sol.t) - 1
    y = next(iter(answers.values()))
    r = Result()
    moving = any(e.has(T) for e in formulas)
    linear = all(sp.diff(e, a, b) == 0 for e in formulas for a in state for b in state)
    r.step("Type", "", f"{count} equations, {'linear' if linear else 'nonlinear'}")
    for i, n in enumerate(names):
        r.step(f"{n} at t = {end:g}", "end of the run", float(y[-1, i]))
        r.step(f"{n}: smallest and largest", "over the whole time", f"{y[:, i].min():.4g} … {y[:, i].max():.4g}")
    points = []
    if not moving:
        slopes = sp.lambdify(state, sp.Matrix(formulas).jacobian(state), "numpy")
        points = resting_points(f, lambda p: np.array(slopes(*p), float), y)
        for p, word in points:
            r.step("Resting point (" + ", ".join(f"{v + 0.0:.4g}" for v in np.where(np.abs(p) < 1e-9, 0, p)) + ")", "every rate is 0; roots of the Jacobian", word)
    if len(answers) == 2:
        gap = float((np.abs(answers["DOP853"] - answers["Radau"]).max(axis=0) / np.maximum(np.ptp(y, axis=0), 1e-9 + 1e-6 * np.abs(y).max(axis=0))).max())
        r.step("Steps of the two solvers", "DOP853 and Radau", f"{sizes['DOP853']} / {sizes['Radau']}")
        r.check("Two solvers agree", gap < 0.01, f"they differ by {100 * gap:.2g} % of the range; the limit is 1 %")
    else:
        gap = None
        only = next(iter(sizes))
        r.step("Steps of the solver", only, str(sizes[only]))
        r.check("Two solvers agree", False, "only one solver could finish, so the answer is not checked")
    if gap is not None and gap >= 0.01:
        r.notes.append("A very small change becomes a big one here. The shape can be right, but do not trust the exact numbers at the end.")
    r.notes.append("Give a number a name, for example a = 1.5, then change it and see what happens.")
    r.data = {"t": t, "y": y, "names": names, "points": points, "gap": gap}

    def plot(fig):
        axes = fig.subplots(1, 2, width_ratios=(3, 2)) if count > 1 else [fig.add_subplot()]
        for i, n in enumerate(names):
            axes[0].plot(t, y[:, i], lw=2, color=(BLUE, RED, INK, "#2f9e44", "#b7791f", "#5b45b0")[i], label=n)
        axes[0].set(xlabel="t")
        axes[0].legend()
        if count > 1:
            ax = axes[1]
            ax.plot(y[:, 0], y[:, 1], color=BLUE, lw=1.5, zorder=2)
            ax.margins(0.12)
            if count == 2 and not moving:
                (a, b), (c, d) = ax.get_xlim(), ax.get_ylim()
                gx, gy = np.meshgrid(np.linspace(a, b, 17), np.linspace(c, d, 17))
                with np.errstate(all="ignore"):
                    u, v = (np.broadcast_to(np.asarray(q, float), gx.shape) / s for q, s in zip(fast(0.0, gx, gy), (b - a, d - c)))
                    size = np.hypot(u, v)
                    u, v = (np.where(size > 0, q / size, 0) for q in (u, v))
                ax.quiver(gx, gy, np.nan_to_num(u), np.nan_to_num(v), color="#b9c7ce", angles="uv", width=0.004, pivot="mid", zorder=1)
                ax.set(xlim=(a, b), ylim=(c, d))
            ax.scatter([y[0, 0]], [y[0, 1]], color=RED, zorder=3)
            ax.scatter([p[0] for p, _ in points], [p[1] for p, _ in points], marker="X", s=70, color=INK, zorder=3)
            ax.set(xlabel=names[0], ylabel=names[1], title="Phase portrait")
        for ax in axes:
            ax.grid(alpha=0.25)
    r.plot = plot
    return r


SYSTEM = """
# rabbits and foxes
rabbits' = a*rabbits - b*rabbits*foxes
foxes' = c*rabbits*foxes - d*foxes
a = 1.1
b = 0.4
c = 0.1
d = 0.4
"""

F = Field
EXAMPLES = (
    ("Spring with a motor on it", {}),
    ("Coffee that gets cold", {"equation": "y' = -0.1*(y - 22)", "start": "90", "end": "60", "h": "0.5"}),
    ("Car on its shock absorbers", {"equation": "y'' + 4*y' + 60*y = 0", "start": "0.1, 0", "end": "3", "h": "0.01"}),
    ("Pendulum with a big swing", {"equation": "y'' + 9.81*sin(y) = 0", "start": "2.5, 0", "end": "10", "h": "0.01"}),
    ("A heart-like beat (Van der Pol)", {"equation": "y'' - 3*(1 - y^2)*y' + y = 0", "start": "0.5, 0", "end": "30", "h": "0.01", "method": AUTOMATIC}),
)
SYSTEMS = (
    ("Rabbits and foxes", {}),
    ("A virus in a town", {"equations": "# parts of the town: healthy, ill, well again\nhealthy' = -a*healthy*ill\nill' = a*healthy*ill - b*ill\nwell' = b*ill\na = 0.4\nb = 0.1", "start": "0.99, 0.01, 0", "end": "120"}),
    ("An electric motor that starts", {"equations": "# current and speed\ncurrent' = (V - R*current - k*speed)/L\nspeed' = (k*current - b*speed)/J\nV = 12\nR = 1\nL = 0.05\nk = 0.1\nJ = 0.001\nb = 0.0005", "start": "0, 0", "end": "1"}),
    ("Two cars on one spring", {"equations": "# places and speeds\nx' = v\nv' = -k*(x - z) - c*(v - w)\nz' = w\nw' = k*(x - z) + c*(v - w)\nk = 4\nc = 0.2", "start": "1, 0, 0, 0", "end": "25"}),
    ("The butterfly (Lorenz)", {"equations": "# a small change becomes a big one\nx' = s*(y - x)\ny' = x*(r - z) - y\nz' = x*y - b*z\ns = 10\nr = 28\nb = 2.6667", "start": "1, 1, 1", "end": "25"}),
)
FIELDS = (
    ("Growth with a limit", {}),
    ("Coffee that gets cold", {"rhs_text": "-0.1*(y - 22)", "start": "90, 60, 5", "end": "40", "low": "0", "high": "100"}),
    ("Two ends: up or away", {"rhs_text": "y*(1 - y)*(y - 2)", "start": "0.3, 0.9, 1.5, 2.4", "end": "6", "low": "-0.5", "high": "3"}),
    ("Pushed by a wave", {"rhs_text": "sin(t) - 0.5*y", "start": "-3, 0, 3", "end": "20", "low": "-4", "high": "4"}),
)

CALCULATORS = [
    Calculator("Solve an equation", "Solvers", "Type an equation in y and t. Get its type, the exact solution when one is found, and a numerical solution.",
               (F("equation", "Equation", default="y'' + 0.6*y' + 9*y = 2*cos(2*t)", kind="text"), F("start", "Initial values y(0), y'(0), ...", default="1, 0", kind="text"),
                F("end", "End time", "", 15, above=0), F("h", "Step", "", 0.05, above=0),
                F("method", "Method", default="Runge-Kutta 4", choices=(*METHODS, AUTOMATIC), kind="choice")), solve, "Boyce and DiPrima, Elementary Differential Equations.", EXAMPLES),
    Calculator("System of equations", "Solvers", "Several equations that change each other, like rabbits and foxes. See them in time, and against each other.",
               (F("equations", "Equations and numbers", default=SYSTEM, kind="text"), F("start", "Starting values", default="10, 5", kind="text"), F("end", "End time", "", 40, above=0)),
               system, "Strogatz, Nonlinear Dynamics and Chaos.", SYSTEMS),
    Calculator("Slope field", "Pictures", "See where solutions of y' = f(t, y) go from several starting points.",
               (F("rhs_text", "y' =", default="y*(1 - y/4)", kind="text"), F("start", "Starting values", default="0.2, 1, 6", kind="text"),
                F("end", "End time", "", 8, above=0), F("low", "Window bottom", "", -1), F("high", "Window top", "", 7)), slope_field, "Direction fields for first-order equations.", FIELDS),
    Calculator("Compare methods", "Pictures", "Measure how fast Euler, Heun and Runge-Kutta 4 converge on your equation.",
               (F("equation", "Equation", default="y'' + 0.6*y' + 9*y = 2*cos(2*t)", kind="text"), F("start", "Initial values y(0), y'(0), ...", default="1, 0", kind="text"),
                F("end", "End time", "", 4, above=0)), convergence, "Order of accuracy of one-step methods."),
]
