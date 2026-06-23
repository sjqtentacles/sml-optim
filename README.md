# sml-optim

[![CI](https://github.com/sjqtentacles/sml-optim/actions/workflows/ci.yml/badge.svg)](https://github.com/sjqtentacles/sml-optim/actions/workflows/ci.yml)

Unconstrained numerical optimization for Standard ML: **gradient descent** (with
a user-supplied gradient) and the derivative-free **Nelder–Mead** simplex
method.

## API

```sml
type vec = real list

Optim.rosenbrock v                 (* the Rosenbrock test function *)
Optim.gd f grad x0 step iters      (* fixed-step gradient descent *)
Optim.nelderMead f simplex0 tol    (* downhill simplex minimization *)
```

- `gd f grad x0 step iters` takes `iters` fixed-step steps in the negative
  gradient direction from `x0`.
- `nelderMead f simplex0 tol` runs the full reflection / expansion /
  contraction / shrink iteration on the initial simplex until the simplex
  spread falls below `tol`.

```sml
Optim.nelderMead Optim.rosenbrock
  [[~1.2, 1.0], [~1.0, 1.0], [~1.2, 1.2]] 1e~8   (* converges near (1,1) *)
```

## Scope and limitations

- Unconstrained minimization only — no bounds, equality, or inequality
  constraints.
- `gd` uses a **fixed** step size (no line search or momentum); convergence and
  stability depend on the chosen step.
- Nelder–Mead is a local, derivative-free method: it finds a local minimum near
  the starting simplex and uses standard coefficients (ρ=1, χ=2, γ=0.5, σ=0.5).
- No automatic differentiation; provide the gradient yourself for `gd` (see
  `sml-ad-rev` / `sml-autodiff`).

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
  optim.sml    gradient descent + Nelder-Mead simplex
  optim.mlb
test/
  test.sml     GD on a bowl, Nelder-Mead on Rosenbrock + convex bowl
```

## License

MIT. See [LICENSE](LICENSE).
