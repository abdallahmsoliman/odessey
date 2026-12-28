# ODEssey

[![Tests](https://github.com/abdallahmsoliman/odessey/actions/workflows/tests.yml/badge.svg)](https://github.com/abdallahmsoliman/odessey/actions/workflows/tests.yml)

**For students who can solve an equation but cannot see what it does.**

![The home screen of ODEssey with its four tools](assets/home.png)

**Status:** Working software.

**Built with:** Python, PySide6, SymPy, SciPy, Matplotlib

**My role:** This is my own project. I had the idea, designed it, built it and tested it.

Type a differential equation and see its solution as a picture. When there is an exact answer, ODEssey finds it and shows how far off the computer's answer is.

## What you can do

- Type an equation and see its solution
- Choose a ready example, like coffee that gets cold or a virus in a town
- Compare the exact answer with the computer's answer
- See every possible path as a field of arrows
- Compare three ways of solving it
- Solve equations that change very suddenly, with automatic steps
- Solve up to six equations together, like rabbits and foxes
- See when the computer's answer cannot be trusted
- Use it in English or in Arabic

## Start it

You need Python 3.12 or newer. On Windows:

```
git clone https://github.com/abdallahmsoliman/odessey.git
cd odessey/code
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

## The tools

| Tool | Use it to |
|---|---|
| [Solve an equation](docs/worked-examples.md#solve-an-equation) | Type an equation in y and t. Get its type, the exact solution when one is found, and a numerical solution. |
| [System of equations](docs/worked-examples.md#system-of-equations) | Several equations that change each other, like rabbits and foxes. See them in time, and against each other. |
| [Slope field](docs/worked-examples.md#slope-field) | See where solutions of y' = f(t, y) go from several starting points. |
| [Compare methods](docs/worked-examples.md#compare-methods) | Measure how fast Euler, Heun and Runge-Kutta 4 converge on your equation. |

## In this repository

| Folder | What is inside |
|---|---|
| [code](code/) | The app |
| [tests](tests/) | The automatic tests |
| [docs](docs/) | Worked examples with pictures |
| [assets](assets/) | The pictures |

## Built on

This project stands on open source work. Thank you to the people who made it.

- [SciPy](https://github.com/scipy/scipy) (BSD licence): the solver with automatic steps (Radau), and the accurate answer to compare with.
- [SymPy](https://github.com/sympy/sympy) (BSD licence): the exact solutions.

The idea, the design and the rest of the code are mine.

## How I checked it

56 automatic tests pass. Six equations with known answers come out right, and the three methods are as accurate as the theory says.

To run the tests yourself, go back to the main folder:

```
cd ..
pytest tests
```

## What is missing

One equation goes up to the fourth order, and a system up to six equations. For a system there is no exact answer, only two solvers that check each other.

<details>
<summary><b>More details</b></summary>

### How it works

- Euler, Heun and Runge-Kutta 4 are written out in the code rather than imported. For stiff equations there is a fourth choice, Radau from SciPy, which finds its own steps.
- SymPy finds closed forms for constant-coefficient and simple first-order equations. Other equations are compared with a high-accuracy solver.
- A system is solved by two different solvers. When they do not agree, the app says it. For two equations it also names the resting points: does the path come in, go out or circle around?
- Slope fields, phase portraits and a convergence plot show behaviour and accuracy.

### Tests in detail

Six equations with known solutions are reproduced, a nonlinear pendulum keeps its energy, and the methods show orders close to 1, 2 and 4.

### Limits in detail

One equation up to fourth order, or a system of up to six first-order equations. The automatic steps show about how many steps the solver needed, not an error for every step.

### Files

| Path | Contents |
|---|---|
| `code/ode.py` | equation parser, Euler, Heun and Runge-Kutta 4, systems, and the four tools |
| `code/arabic.py` | the Arabic words |
| `code/calcsheet/` | shared inputs, checks, reports and window |
| `tests/` | tests |
| `docs/` | worked examples |
| `assets/` | screenshots |

### References

- Boyce and DiPrima, Elementary Differential Equations
- Direction fields for first-order equations
- Order of accuracy of one-step methods

</details>

<div dir="rtl">

## بالعربية

اكتب معادلة تفاضلية وشاهد حلها كصورة. إن وُجدت إجابة دقيقة يجدها ODEssey ويعرض كم تبتعد إجابة الحاسوب عنها.

- اكتب معادلة وشاهد حلها
- قارن الإجابة الدقيقة بإجابة الحاسوب
- شاهد كل المسارات الممكنة كحقل من الأسهم
- قارن ثلاث طرق للحل
- حل معادلات تتغير فجأة
- حل حتى ست معادلات معًا، مثل الأرانب والثعالب
- اعرف متى لا تثق بإجابة الحاسوب
- استخدمه بالإنجليزية أو بالعربية

</div>

## License

MIT, see [LICENSE](LICENSE).

Made by [Abdallah Soliman](https://abdallahmsoliman.github.io/) · [LinkedIn](https://www.linkedin.com/in/abdallah392)
