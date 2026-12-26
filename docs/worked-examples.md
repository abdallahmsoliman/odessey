# Worked examples

Each calculator run with its starting values. The app's **Export report** button writes the same kind of sheet for your own numbers.

## Solve an equation

![Solve an equation](../assets/solve-an-equation.png)

Type an equation in y and t. Get its type, the exact solution when one is found, and a numerical solution.

### Inputs

| Input | Value |
|---|---|
| Equation | y'' + 0.6*y' + 9*y = 2*cos(2*t)  |
| Initial values y(0), y'(0), ... | 1, 0  |
| End time | 15  |
| Step | 0.05  |
| Method | Runge-Kutta 4  |

### Calculation

| Quantity | Formula | Result |
|---|---|---|
| Type |  | order 2, linear, constant coefficients |
| Characteristic roots | det(λI − A) = 0 | -0.3+2.985i, -0.3-2.985i |
| Stability | real parts of the roots | decays |
| Natural frequency | ωₙ = √a₀ | 3 rad/s |
| Damping ratio | ζ = a₁ / (2ωₙ) | 0.1 |
| Exact solution | y(t) | (30*(6*sin(2*t) + 25*cos(2*t))*exp(3*t/10) + sqrt(11)*sin(9*sqrt(11)*t/10) + 1233*cos(9*sqrt(11)*t/10))*exp(-3*t/10)/1983 |
| y at t = 15 | Runge-Kutta 4, 300 steps | -0.02648 |
| Largest error | compared with the exact solution | 8.9613e-06 |

### Checks

- **PASS** Step is small enough: error is 0.0009 % of the largest value; the limit is 1 %

Reference: Boyce and DiPrima, Elementary Differential Equations.

## System of equations

![System of equations](../assets/system-of-equations.png)

Several equations that change each other, like rabbits and foxes. See them in time, and against each other.

### Inputs

| Input | Value |
|---|---|
| Equations and numbers | # rabbits and foxes<br>rabbits' = a*rabbits - b*rabbits*foxes<br>foxes' = c*rabbits*foxes - d*foxes<br>a = 1.1<br>b = 0.4<br>c = 0.1<br>d = 0.4  |
| Starting values | 10, 5  |
| End time | 40  |

### Calculation

| Quantity | Formula | Result |
|---|---|---|
| Type |  | 2 equations, nonlinear |
| rabbits at t = 40 | end of the run | 3.4277 |
| rabbits: smallest and largest | over the whole time | 0.5085 … 13.68 |
| foxes at t = 40 | end of the run | 0.92145 |
| foxes: smallest and largest | over the whole time | 0.9158 … 6.155 |
| Resting point (0, 0) | every rate is 0; roots of the Jacobian | saddle |
| Resting point (4, 2.75) | every rate is 0; roots of the Jacobian | circles around |
| Steps of the two solvers | DOP853 and Radau | 82 / 1266 |

### Checks

- **PASS** Two solvers agree: they differ by 5.7e-06 % of the range; the limit is 1 %

### Assumptions and notes

- Give a number a name, for example a = 1.5, then change it and see what happens.

Reference: Strogatz, Nonlinear Dynamics and Chaos.

## Slope field

![Slope field](../assets/slope-field.png)

See where solutions of y' = f(t, y) go from several starting points.

### Inputs

| Input | Value |
|---|---|
| y' = | y*(1 - y/4)  |
| Starting values | 0.2, 1, 6  |
| End time | 8  |
| Window bottom | -1  |
| Window top | 7  |

### Calculation

| Quantity | Formula | Result |
|---|---|---|
| From y(0) = 0.2 | y at the end of the curve | y(8) = 3.975 |
| From y(0) = 1 | y at the end of the curve | y(8) = 3.996 |
| From y(0) = 6 | y at the end of the curve | y(8) = 4 |

Reference: Direction fields for first-order equations.

## Compare methods

![Compare methods](../assets/compare-methods.png)

Measure how fast Euler, Heun and Runge-Kutta 4 converge on your equation.

### Inputs

| Input | Value |
|---|---|
| Equation | y'' + 0.6*y' + 9*y = 2*cos(2*t)  |
| Initial values y(0), y'(0), ... | 1, 0  |
| End time | 4  |

### Calculation

| Quantity | Formula | Result |
|---|---|---|
| Runge-Kutta 4: measured order | theory says 4 | 4.0084 |
| Heun: measured order | theory says 2 | 2.0052 |
| Euler: measured order | theory says 1 | 1.1133 |

### Assumptions and notes

- Halving the step divides the error by about 2, 4 and 16 for orders 1, 2 and 4.

Reference: Order of accuracy of one-step methods.
