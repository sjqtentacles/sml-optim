signature OPTIM =
sig
  type vec = real list

  (* Raised when a gradient, direction or simplex does not match the dimension
     of the problem. *)
  exception Dimension of string

  (* A worked example objective (and its known minimiser (1,1)). *)
  val rosenbrock : vec -> real

  (* Plain fixed-step gradient descent for `n` steps; `x0` itself when
     n <= 0. *)
  val gd : (vec -> real) -> (vec -> vec) -> vec -> real -> int -> vec

  (* Nelder-Mead downhill simplex: best vertex after convergence. The start
     simplex must hold at least dim+1 vertices of length dim. Stops when the objective
     values differ by less than `tol` and the vertices lie within sqrt tol of
     each other (relative to their size when it exceeds 1), or after 1000
     iterations. *)
  val nelderMead : (vec -> real) -> vec list -> real -> vec

  (* The outcome of an iterative optimiser. `converged` is true exactly when
     the gradient norm at `x` is below `tol`, also if `x` was reached on the
     last allowed iteration. *)
  type result = { x : vec, value : real, iters : int, converged : bool }

  (* Central-difference numerical gradient of `f` at `x` with step `h`. *)
  val numGrad : (vec -> real) -> real -> vec -> vec

  (* Backtracking (Armijo) line search along direction `dir` from `x`: starting
     from step `t0`, halve until f(x + t*dir) <= f(x) + c*t*(grad . dir), and
     return that step length. Returns 0.0 if no step of at least `tmin` is
     acceptable. `dir` should be a descent direction (typically the negative
     gradient). *)
  val lineSearch : (vec -> real)        (* f *)
                 -> vec -> real          (* gradient at x, Armijo constant c *)
                 -> vec -> vec            (* x, dir *)
                 -> { t0 : real, tmin : real }
                 -> real

  (* Gradient descent with momentum (heavy ball): velocity v <- mu*v - lr*grad,
     x <- x + v. Stops early when the gradient norm falls below `tol`. *)
  val momentum : (vec -> real) -> (vec -> vec)
               -> { x0 : vec, lr : real, mu : real, iters : int, tol : real }
               -> result

  (* Adam (Kingma & Ba). Stops early when the gradient norm falls below `tol`. *)
  val adam : (vec -> real) -> (vec -> vec)
           -> { x0 : vec, lr : real, beta1 : real, beta2 : real
              , eps : real, iters : int, tol : real }
           -> result

  (* Gradient descent with an Armijo backtracking line search each step; uses a
     numerical gradient if none is supplied (central differences with step
     max (1E~6, 1E~13 * |x_i|), so a gradient below the rounding error of `f`
     divided by that step is not resolved). Stops on small gradient norm, or
     with `converged = false` when the line search finds no acceptable step. *)
  val minimize : (vec -> real) -> (vec -> vec) option
               -> { x0 : vec, iters : int, tol : real }
               -> result
end
