import numpy as np
import pytest
from matplotlib.figure import Figure

import ode
from calcsheet import InputError, to_markdown

CALCS = {c.name: c for c in ode.CALCULATORS}
solve = CALCS["Solve an equation"].run


@pytest.mark.parametrize("calc", CALCS.values(), ids=CALCS)
def test_defaults_run_plot_and_export(calc):
    result = calc.run()
    figure = Figure()
    result.plot(figure)
    figure.canvas.draw()
    assert calc.name in to_markdown(calc, {}, result)


@pytest.mark.parametrize("equation,start,answer", [
    ("y' = -2*y", "3", lambda t: 3 * np.exp(-2 * t)),
    ("y'' + 4*y = 0", "1, 0", lambda t: np.cos(2 * t)),
    ("y'' + 2*y' + y = 0", "1, 0", lambda t: (1 + t) * np.exp(-t)),
    ("y'' + y = sin(t)", "0, 0", lambda t: (np.sin(t) - t * np.cos(t)) / 2),
    ("y' = y*(1 - y)", "0.5", lambda t: 1 / (1 + np.exp(-t))),
    ("2*y'' = 6", "0, 1", lambda t: t + 1.5 * t**2),
])
def test_known_solutions(equation, start, answer):
    d = solve(equation=equation, start=start, end=4, h=0.01).data
    assert d["exact"] is not None
    assert np.allclose(d["truth"], answer(d["t"]), atol=1e-7)
    assert d["error"] < 1e-6


def test_nonlinear_pendulum_conserves_energy():
    d = solve(equation="y'' + 9.81*sin(y) = 0", start="2, 0", end=10, h=0.005).data
    assert d["exact"] is None
    energy = d["y"][:, 1]**2 / 2 - 9.81 * np.cos(d["y"][:, 0])
    assert np.ptp(energy) < 1e-5


def test_methods_have_their_theoretical_order():
    d = CALCS["Compare methods"].run().data
    assert d["Euler"] == pytest.approx(1, abs=0.35)
    assert d["Heun"] == pytest.approx(2, abs=0.2)
    assert d["Runge-Kutta 4"] == pytest.approx(4, abs=0.2)


@pytest.mark.parametrize("equation,message", [
    ("y'' + y", "one = sign"), ("y = 3", "derivative"), ("y' = foo(y)", "not a known name"),
    ("y' = y.__class__", "Use numbers"), ("y' = t.free_symbols", "not a known name"), ("y' = (y", "Cannot read"),
    ("sin(y') = 1", "highest derivative"), ("y' = __import__('os')", "Use numbers"),
])
def test_bad_equations_are_explained(equation, message):
    with pytest.raises(InputError, match=message):
        solve(equation=equation, start="1")


def test_wrong_number_of_initial_values():
    with pytest.raises(InputError, match="2 values"):
        solve(equation="y'' = 1", start="1")


def test_blow_up_is_reported():
    with pytest.raises(InputError):
        solve(equation="y' = y^2", start="1", end=3, h=0.01)


def test_logistic_curves_reach_capacity():
    for _, y in CALCS["Slope field"].run(end=20).data["curves"]:
        assert y[-1] == pytest.approx(4, abs=1e-3)


def test_stiff_equations_need_few_automatic_steps():
    solve = {c.name: c for c in ode.CALCULATORS}["Solve an equation"]
    stiff = dict(equation="y' = -5000*(y - cos(t))", start="0", end=2)
    with pytest.raises(InputError):
        solve.run(**stiff, h=0.01, method="Runge-Kutta 4")                      # normal steps blow up
    good = solve.run(**stiff, h=0.01, method=ode.AUTOMATIC)
    steps = int(next(s.formula for s in good.steps if s.name.startswith("y at t")).split(", ")[1].split()[0])
    assert good.data["error"] < 1e-5 and steps < 200 and all(c.ok for c in good.checks)


def test_automatic_steps_agree_with_the_exact_solution():
    good = {c.name: c for c in ode.CALCULATORS}["Solve an equation"].run(method=ode.AUTOMATIC)
    assert good.data["error"] < 1e-5


def test_van_der_pol_with_a_sudden_jump():
    good = {c.name: c for c in ode.CALCULATORS}["Solve an equation"].run(equation="y'' = 300*(1 - y^2)*y' - y", start="2, 0", end=500, method=ode.AUTOMATIC)
    assert abs(good.data["y"][:, 0]).max() == pytest.approx(2, abs=0.05)


SYSTEM = {c.name: c for c in ode.CALCULATORS}["System of equations"]


def test_system_matches_a_circle():
    d = SYSTEM.run(equations="x' = w*y\ny' = -w*x\nw = 2", start="0, 1", end=5).data
    assert np.abs(d["y"][:, 0] - np.sin(2 * d["t"])).max() < 1e-6 and d["points"][0][1] == "circles around"


def test_rabbits_and_foxes_keep_their_constant_and_their_resting_points():
    d = SYSTEM.run().data
    x, y = d["y"].T
    kept = 0.1 * x - 0.4 * np.log(x) + 0.4 * y - 1.1 * np.log(y)
    assert np.ptp(kept) < 1e-6
    assert [(tuple(np.round(p, 6)), w) for p, w in d["points"]] == [((0.0, 0.0), "saddle"), ((4.0, 2.75), "circles around")]


@pytest.mark.parametrize("text, word", [("x' = -x\ny' = -2*y", "pulls in"), ("x' = -x - 5*y\ny' = 5*x - y", "spirals in"), ("x' = 0.1*x - y\ny' = x + 0.1*y", "spirals out"), ("x' = 0.1*x\ny' = 0.2*y", "pushes away")])
def test_resting_point_is_named(text, word):
    assert SYSTEM.run(equations=text, start="1, 1", end=3).data["points"][0][1] == word


def test_chaos_is_not_trusted():
    lorenz = "x' = 10*(y - x)\ny' = x*(28 - z) - y\nz' = x*y - 8/3*z"
    checks = lambda end: [c.ok for c in SYSTEM.run(equations=lorenz, start="1, 1, 1", end=end).checks]
    assert checks(5) == [True] and checks(60) == [False]


def test_stiff_system_still_gives_an_answer():
    r = SYSTEM.run(equations="x' = -0.04*x + 1e4*y*z\ny' = 0.04*x - 1e4*y*z - 3e7*y^2\nz' = 3e7*y^2", start="1, 0, 0", end=400)
    assert r.data["y"][-1, 0] == pytest.approx(0.4505, rel=1e-3) and r.data["y"][-1].sum() == pytest.approx(1)


@pytest.mark.parametrize("change", [{"equations": "x = 1"}, {"equations": "x' = q"}, {"equations": "x' = 1\nx' = 2"}, {"equations": "sin' = 1"}, {"equations": "x' = __import__('os')"}, {"start": "1"}, {"equations": "x' = x^2", "start": "1", "end": 5}])
def test_bad_system_is_refused(change):
    with pytest.raises(InputError):
        SYSTEM.run(**change)
