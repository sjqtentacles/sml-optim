structure Tests = struct open Harness structure O = Optim
fun grad [x,y] = [~2.0*(1.0-x) - 400.0*x*(y-x*x), 200.0*(y-x*x)]
  | grad _ = raise Fail "dim"
fun run () = let
  val x = O.gd O.rosenbrock grad [~1.0,1.0] 0.001 8000
  val () = section "Rosenbrock minimum (gradient descent)"
  val () = checkRealTol 0.15 "x~1" (1.0, List.nth (x,0))
  val () = checkRealTol 0.15 "y~1" (1.0, List.nth (x,1))

  (* Nelder-Mead from a non-degenerate starting simplex must drive Rosenbrock
     to its minimum at (1,1).  A stub returning the best *starting* vertex
     (the old behaviour) would stay near (-1.2,1) and fail these. *)
  val () = section "Rosenbrock minimum (Nelder-Mead)"
  val simplex = [[~1.2, 1.0], [~1.0, 1.0], [~1.2, 1.2]]
  val nm = O.nelderMead O.rosenbrock simplex 1E~10
  val () = checkRealTol 0.02 "nm x~1" (1.0, List.nth (nm, 0))
  val () = checkRealTol 0.02 "nm y~1" (1.0, List.nth (nm, 1))
  val () = check "nm objective near 0" (O.rosenbrock nm < 1E~3)

  (* A simple convex bowl f(x,y) = (x-3)^2 + (y+2)^2 -> min at (3,-2). *)
  val () = section "Nelder-Mead on a convex bowl"
  fun bowl [x,y] = (x-3.0)*(x-3.0) + (y+2.0)*(y+2.0)
    | bowl _ = raise Fail "dim"
  val nm2 = O.nelderMead bowl [[0.0,0.0],[1.0,0.0],[0.0,1.0]] 1E~12
  val () = checkRealTol 0.01 "bowl x~3"  (3.0,  List.nth (nm2, 0))
  val () = checkRealTol 0.01 "bowl y~-2" (~2.0, List.nth (nm2, 1))

  (* gradient of the bowl f=(x-3)^2+(y+2)^2 is [2(x-3), 2(y+2)] *)
  fun bowlGrad [x,y] = [2.0*(x-3.0), 2.0*(y+2.0)]
    | bowlGrad _ = raise Fail "dim"

  val () = section "numGrad matches analytic gradient"
  val ng = O.numGrad bowl 1.0E~6 [0.0, 0.0]
  val ag = bowlGrad [0.0, 0.0]
  val () = checkRealTol 1E~4 "dx" (List.nth (ag,0), List.nth (ng,0))
  val () = checkRealTol 1E~4 "dy" (List.nth (ag,1), List.nth (ng,1))

  val () = section "momentum minimises the bowl"
  val rm = O.momentum bowl bowlGrad
             { x0 = [0.0,0.0], lr = 0.05, mu = 0.9, iters = 2000, tol = 1E~6 }
  val () = checkRealTol 1E~3 "mom x~3"  (3.0,  List.nth (#x rm, 0))
  val () = checkRealTol 1E~3 "mom y~-2" (~2.0, List.nth (#x rm, 1))
  val () = check "mom converged flag" (#converged rm)
  val () = check "mom value near 0" (#value rm < 1E~5)

  val () = section "adam minimises the bowl"
  val ra = O.adam bowl bowlGrad
             { x0 = [0.0,0.0], lr = 0.1, beta1 = 0.9, beta2 = 0.999
             , eps = 1E~8, iters = 5000, tol = 1E~6 }
  val () = checkRealTol 1E~2 "adam x~3"  (3.0,  List.nth (#x ra, 0))
  val () = checkRealTol 1E~2 "adam y~-2" (~2.0, List.nth (#x ra, 1))
  val () = check "adam value near 0" (#value ra < 1E~3)

  val () = section "lineSearch returns a descending step"
  val x0ls = [0.0, 0.0]
  val gls = bowlGrad x0ls
  val dirls = List.map (fn gi => ~gi) gls     (* steepest descent *)
  val t = O.lineSearch bowl gls 1.0E~4 x0ls dirls { t0 = 1.0, tmin = 1.0E~10 }
  val () = check "accepted step > 0" (t > 0.0)
  val fnew = bowl (ListPair.map (fn (a,b) => a + t*b) (x0ls, dirls))
  val () = check "line search decreases f" (fnew < bowl x0ls)

  val () = section "minimize (line search) on bowl, numerical gradient"
  val rmin = O.minimize bowl NONE { x0 = [0.0,0.0], iters = 200, tol = 1E~8 }
  val () = checkRealTol 1E~3 "min x~3"  (3.0,  List.nth (#x rmin, 0))
  val () = checkRealTol 1E~3 "min y~-2" (~2.0, List.nth (#x rmin, 1))
  val () = check "min converged" (#converged rmin)

  val () = section "adam on Rosenbrock approaches (1,1)"
  val rr = O.adam O.rosenbrock grad
             { x0 = [~1.0,1.0], lr = 0.01, beta1 = 0.9, beta2 = 0.999
             , eps = 1E~8, iters = 20000, tol = 1E~6 }
  val () = check "rosenbrock adam value small" (#value rr < 1E~2)
in Harness.run () end end
