signature OPTIM =
sig
  type vec = real list

  (* A worked example objective (and its known minimiser (1,1)). *)
  val rosenbrock : vec -> real

  (* Plain fixed-step gradient descent for `n` steps (unchanged). *)
  val gd : (vec -> real) -> (vec -> vec) -> vec -> real -> int -> vec

  (* Nelder-Mead downhill simplex (unchanged): best vertex after convergence. *)
  val nelderMead : (vec -> real) -> vec list -> real -> vec

  (* The outcome of an iterative optimiser. *)
  type result = { x : vec, value : real, iters : int, converged : bool }

  (* Central-difference numerical gradient of `f` at `x` with step `h`. *)
  val numGrad : (vec -> real) -> real -> vec -> vec

  (* Backtracking (Armijo) line search along direction `dir` from `x`: starting
     from step `t0`, halve until f(x + t*dir) <= f(x) + c*t*(grad . dir), or the
     step underflows `tmin`. Returns the accepted step length. `dir` should be a
     descent direction (typically the negative gradient). *)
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
     numerical gradient if none is supplied. Stops on small gradient norm. *)
  val minimize : (vec -> real) -> (vec -> vec) option
               -> { x0 : vec, iters : int, tol : real }
               -> result
end
