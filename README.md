# ODEssey

[![Tests](https://github.com/EdroSoli/odessey/actions/workflows/tests.yml/badge.svg)](https://github.com/EdroSoli/odessey/actions/workflows/tests.yml)

**For students who can solve an equation but cannot see what it does.**

![The home screen of ODEssey with its three tools](assets/home.png)

**Status:** Working software.

**Built with:** Python, PySide6, SymPy, SciPy, Matplotlib

**My role:** This is my own project. I had the idea, designed it, built it and tested it.

Type a differential equation and see its solution as a picture. When there is an exact answer, ODEssey finds it and shows how far off the computer's answer is.

## What you can do

- Type an equation and see its solution
- Compare the exact answer with the computer's answer
- See every possible path as a field of arrows
- Compare three ways of solving it

## Start it

You need Python 3.12 or newer. On Windows:

```
git clone https://github.com/EdroSoli/odessey.git
cd odessey/code
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

## The tools

| Tool | Use it to |
|---|---|
| [Solve an equation](assets/worked-examples.md#solve-an-equation) | Type an equation in y and t. Get its type, the exact solution when one is found, and a numerical solution. |
| [Slope field](assets/worked-examples.md#slope-field) | See where solutions of y' = f(t, y) go from several starting points. |
| [Compare methods](assets/worked-examples.md#compare-methods) | Measure how fast Euler, Heun and Runge-Kutta 4 converge on your equation. |

## How I checked it

22 automatic tests pass. Six equations with known answers come out right, and the three methods are as accurate as the theory says.

To run the tests yourself:

```
pytest
```

## What is missing

It solves one equation at a time, up to the fourth order. Equations that change very suddenly need very small steps.

<details>
<summary><b>More details</b></summary>

### How it works

- Euler, Heun and Runge-Kutta 4 are written out in the code rather than imported.
- SymPy finds closed forms for constant-coefficient and simple first-order equations. Other equations are compared with a high-accuracy solver.
- Slope fields, phase portraits and a convergence plot show behaviour and accuracy.

### Tests in detail

Six equations with known solutions are reproduced, a nonlinear pendulum keeps its energy, and the methods show orders close to 1, 2 and 4.

### Limits in detail

One equation up to fourth order, explicit methods only, so stiff equations need very small steps.

### Files

| Path | Contents |
|---|---|
| `code/ode.py` | equation parser, Euler, Heun and Runge-Kutta 4, and the three tools |
| `code/calcsheet/` | shared inputs, checks, reports and window |
| `code/tests/` | tests |
| `assets/` | screenshots and worked examples |

### References

- Boyce and DiPrima, Elementary Differential Equations
- Direction fields for first-order equations
- Order of accuracy of one-step methods

</details>

## License

MIT, see [LICENSE](LICENSE).

Made by [Abdallah Soliman](https://edrosoli.github.io/) · [LinkedIn](https://www.linkedin.com/in/abdallah392)
