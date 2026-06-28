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

- `gd` takes `iters` fixed-step steps in the negative gradient direction.
- `momentum`/`adam` iterate their respective update rules, stopping early when
  the gradient norm falls below `tol` (reported via `#converged`).
- `lineSearch` halves the step from `t0` until the Armijo sufficient-decrease
  condition holds (or the step underflows `tmin`).
- `minimize` runs steepest descent with a backtracking line search each step;
  pass `NONE` for the gradient to use `numGrad`.
- `nelderMead` runs the reflection / expansion / contraction / shrink iteration
  until the simplex spread falls below `tol`.

```sml
fun bowl [x,y] = (x-3.0)*(x-3.0) + (y+2.0)*(y+2.0) | bowl _ = raise Fail "dim"

val r = Optim.minimize bowl NONE { x0 = [0.0,0.0], iters = 200, tol = 1e~8 }
#x r           (* ~ [3.0, ~2.0] *)
#converged r   (* true *)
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
test/
  test.sml     momentum/Adam/line-search/minimize on a bowl, Nelder-Mead, Rosenbrock
```

## License

MIT. See [LICENSE](LICENSE).
