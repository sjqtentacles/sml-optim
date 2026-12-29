# sml-optim

[![CI](https://github.com/sjqtentacles/sml-optim/actions/workflows/ci.yml/badge.svg)](https://github.com/sjqtentacles/sml-optim/actions/workflows/ci.yml)

Unconstrained numerical optimization for Standard ML: fixed-step **gradient
descent**, **momentum** and **Adam** steppers, gradient descent with **Armijo
backtracking line search**, a central-difference **numerical gradient**, and the
derivative-free **Nelder–Mead** simplex method. Iterative optimisers return a
`result` record reporting the final point, value, iteration count, and whether
the gradient-norm convergence test was met.

## API

```sml
type vec = real list
type result = { x : vec, value : real, iters : int, converged : bool }

Optim.rosenbrock v                 (* the Rosenbrock test function *)
Optim.gd f grad x0 step iters      (* fixed-step gradient descent *)
Optim.nelderMead f simplex0 tol    (* downhill simplex minimization *)

Optim.numGrad f h x                (* central-difference gradient *)
Optim.lineSearch f g c x dir { t0, tmin }      (* Armijo step length *)
Optim.momentum f g { x0, lr, mu, iters, tol }  (* heavy-ball -> result *)
Optim.adam f g { x0, lr, beta1, beta2, eps, iters, tol }  (* -> result *)
Optim.minimize f gradOpt { x0, iters, tol }    (* GD + line search -> result *)
```

- `gd` takes `iters` fixed-step steps in the negative gradient direction
  (none when `iters <= 0`).
- `momentum`/`adam` iterate their respective update rules, stopping early when
  the gradient norm falls below `tol` (reported via `#converged`).
- `lineSearch` halves the step from `t0` until the Armijo sufficient-decrease
  condition holds; it returns `0.0` when no step of at least `tmin` does.
- `minimize` runs steepest descent with a backtracking line search each step;
  pass `NONE` for the gradient to use central differences with step `1E~6`
  (larger for coordinates beyond `1E7`). It stops with `converged = false` when the
  line search fails.
- `nelderMead` runs the reflection / expansion / contraction / shrink iteration
  until the spread of objective values falls below `tol` and the vertices lie
  within `sqrt tol` of each other. The start simplex needs at least
  `dim + 1` vertices.
- A gradient, direction or simplex of the wrong dimension raises
  `Optim.Dimension`.

```sml
fun bowl [x,y] = (x-3.0)*(x-3.0) + (y+2.0)*(y+2.0) | bowl _ = raise Fail "dim"

val r = Optim.minimize bowl NONE { x0 = [0.0,0.0], iters = 200, tol = 1e~8 }
#x r           (* ~ [3.0, ~2.0] *)
#converged r   (* true *)
```

## Example

`make example` builds and runs [`examples/demo.sml`](examples/demo.sml), which
minimizes a fixed convex bowl with `numGrad`, `lineSearch`, `gd`, `momentum`,
`adam`, and `minimize`, then minimizes the Rosenbrock function with
`nelderMead`, all from literal fixed starting points (output is
byte-identical under MLton and Poly/ML):

```
Bowl f(x,y) = (x-3)^2 + (y+2)^2, known minimum (3, -2):

  numGrad at (1,1)    = [~4.000000, 6.000000]
  gradBowl at (1,1)   = [~4.000000, 6.000000]
  lineSearch step from (0,0) along -grad = 0.500000

  gd (step 0.1, 50 iters)      -> x = [2.999957, ~1.999971], f = 0.000000
  momentum (lr .1 mu .8)       -> x = [3.000000, ~2.000000], f = 0.000000, iters = 200, converged = true
  adam (lr .1)                 -> x = [3.000000, ~2.000000], f = 0.000000, iters = 461, converged = true
  minimize (line search, numGrad) -> x = [3.000000, ~2.000000], f = 0.000000, iters = 1, converged = true

Rosenbrock f(x,y) = (1-x)^2 + 100(y-x^2)^2, known minimum (1,1):

  nelderMead (simplex at origin) -> x = [1.000001, 1.000002], f = 0.000000
```

## Scope and limitations

- Unconstrained minimization only — no bounds, equality, or inequality
  constraints.
- First-order methods only (gradient descent, momentum, Adam, line search) plus
  derivative-free Nelder–Mead; no second-order/quasi-Newton (L-BFGS) methods.
- All methods are local; they find a local minimum near the start. Nelder–Mead
  uses standard coefficients (ρ=1, χ=2, γ=0.5, σ=0.5).
- Provide the gradient yourself (or rely on `numGrad`/`minimize`); see
  `sml-ad-rev` / `sml-autodiff` for automatic differentiation.

## Installing with smlpkg

```sh
smlpkg add github.com/sjqtentacles/sml-optim
smlpkg sync
```

Reference from your `.mlb`:

```
lib/github.com/sjqtentacles/sml-optim/optim.mlb
```

## Building and testing

```sh
make test        # MLton
make test-poly   # Poly/ML
make all-tests   # both
make clean
```

## Project layout

```
sml.pkg
Makefile
lib/github.com/sjqtentacles/sml-optim/
  optim.sig
  optim.sml    gradient descent, momentum, Adam, line search, Nelder-Mead
  optim.mlb
examples/
  demo.sml     bowl minimized by gd/momentum/adam/minimize; Rosenbrock by Nelder-Mead
test/
  test.sml     momentum/Adam/line-search/minimize on a bowl, Nelder-Mead, Rosenbrock
```

## License

MIT. See [LICENSE](LICENSE).
