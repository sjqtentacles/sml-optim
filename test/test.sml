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

  fun raisesDim name thunk =
    check name ((ignore (thunk ()); false) handle O.Dimension _ => true | _ => false)
  fun square [x] = x * x
    | square _ = raise Fail "dim"
  fun near (tol, xs, ys) =
    ListPair.allEq (fn (a, b) => Real.abs (a - b) <= tol) (xs, ys)

  val () = section "Nelder-Mead does not stop on a simplex that straddles the minimum"
  val () = check "2-D, all vertices at f = 1"
             (near (1E~4, [3.0, ~2.0],
                    O.nelderMead bowl [[2.0,~2.0],[4.0,~2.0],[3.0,~1.0]] 1E~12))
  val () = check "1-D, vertices at -1 and 1"
             (near (1E~4, [0.0], O.nelderMead square [[~1.0],[1.0]] 1E~12))
  val () = check "converged simplex at a large coordinate"
             (near (1E2, [1.0E9],
                    O.nelderMead (fn [x] => square [(x - 1.0E9) / 1.0E6] | _ => raise Fail "dim")
                                 [[0.0],[1.0E8]] 1E~10))

  val () = check "more than dim+1 vertices"
             (near (1E~4, [3.0, ~2.0],
                    O.nelderMead bowl [[0.0,0.0],[1.0,0.0],[0.0,1.0],[1.0,1.0],[2.0,3.0]] 1E~12))
  val () = check "zero-dimensional problem"
             (null (O.nelderMead (fn _ => 1.0) [[]] 1E~12))

  val () = section "dimension mismatches raise Dimension"
  fun sumSq v = List.foldl (fn (a, s) => s + a * a) 0.0 v
  fun short v = [2.0 * hd v]
  val x2 = [1.0, 2.0]
  val () = raisesDim "gd" (fn () => O.gd sumSq short x2 0.1 1)
  val () = raisesDim "momentum" (fn () =>
             O.momentum sumSq short { x0 = x2, lr = 0.1, mu = 0.0, iters = 3, tol = 1E~9 })
  val () = raisesDim "adam" (fn () =>
             O.adam sumSq short { x0 = x2, lr = 0.1, beta1 = 0.9, beta2 = 0.999
                                , eps = 1E~8, iters = 3, tol = 1E~9 })
  val () = raisesDim "minimize" (fn () =>
             O.minimize sumSq (SOME short) { x0 = x2, iters = 3, tol = 1E~9 })
  val () = raisesDim "lineSearch gradient" (fn () =>
             O.lineSearch sumSq [2.0] 1E~4 x2 [~2.0,~4.0] { t0 = 1.0, tmin = 1E~10 })
  val () = raisesDim "lineSearch direction" (fn () =>
             O.lineSearch sumSq [2.0,4.0] 1E~4 x2 [~2.0] { t0 = 1.0, tmin = 1E~10 })
  val () = raisesDim "nelderMead with too few vertices" (fn () =>
             O.nelderMead bowl [[0.0,0.0],[1.0,0.0]] 1E~12)
  val () = raisesDim "nelderMead with a short vertex" (fn () =>
             O.nelderMead sumSq [[0.0,0.0],[1.0],[0.0,1.0]] 1E~12)
  val () = raisesDim "nelderMead with an empty simplex" (fn () =>
             O.nelderMead bowl [] 1E~12)

  val () = section "minimize with a numerical gradient far from the origin"
  fun far [x] = (x - 1.0E12) * (x - 1.0E12)
    | far _ = raise Fail "dim"
  val rf = O.minimize far NONE { x0 = [1.0E11], iters = 200, tol = 1E~8 }
  val () = check "moves to x near 1E12" (near (1.0, [1.0E12], #x rf))

  (* e^d - d with d = x - c: minimum at d = 0, very lopsided *)
  fun lopsided c [x] = Math.exp (x - c) - (x - c)
    | lopsided _ _ = raise Fail "dim"
  fun lopsidedAt c =
    let val r = O.minimize (lopsided c) NONE { x0 = [c + 1.0], iters = 100, tol = 1E~4 }
    in #converged r andalso near (1E~3, [c], #x r) end
  val () = check "the step stays small at x near 1E6" (lopsidedAt 1.0E6)
  val () = check "the step stays small at x near 1E8" (lopsidedAt 1.0E8)

  val () = section "step and iteration limits"
  (* the gradient gives up instead of letting a runaway loop hang the suite *)
  val calls = ref 0
  fun limited v = (calls := !calls + 1;
                   if !calls > 1000 then raise Fail "runaway" else List.map (fn _ => 0.0) v)
  val () = check "gd with a negative step count returns x0"
             (near (0.0, [5.0], O.gd square limited [5.0] 0.1 ~1) handle Fail _ => false)
  val r1 = O.minimize bowl (SOME bowlGrad) { x0 = [0.0,0.0], iters = 1, tol = 1E~8 }
  val () = checkBool "minimize converged on the last step" (true, #converged r1)
  val () = checkInt "minimize iters" (1, #iters r1)
  val r0 = O.minimize bowl (SOME bowlGrad) { x0 = [0.0,0.0], iters = 0, tol = 1E~8 }
  val () = checkBool "minimize capped before the minimum" (false, #converged r0)
  val () = checkInt "minimize capped iters" (0, #iters r0)
  val () = checkBool "momentum starting at the minimum" (true, #converged
             (O.momentum bowl bowlGrad { x0 = [3.0,~2.0], lr = 0.1, mu = 0.0
                                       , iters = 0, tol = 1E~8 }))
  val () = checkBool "adam starting at the minimum" (true, #converged
             (O.adam bowl bowlGrad { x0 = [3.0,~2.0], lr = 0.1, beta1 = 0.9, beta2 = 0.999
                                   , eps = 1E~8, iters = 0, tol = 1E~8 }))

  val () = section "line search failure"
  val () = checkReal "ascent direction gives 0" (0.0,
             O.lineSearch square [2.0] 1.0E~4 [1.0] [2.0] { t0 = 1.0, tmin = 1.0E~3 })
  val () = checkReal "a step equal to tmin is accepted" (0.5,
             O.lineSearch square [2.0] 1.0E~4 [1.0] [~2.0] { t0 = 1.0, tmin = 0.5 })
  val evals = ref 0
  fun undefined _ = (evals := !evals + 1;
                     if !evals > 5000 then raise Fail "runaway" else 0.0 / 0.0)
  val () = check "terminates on NaN with tmin = 0"
             (Real.== (0.0, O.lineSearch undefined [2.0] 1.0E~4 [1.0] [~2.0]
                              { t0 = 1.0, tmin = 0.0 }) handle Fail _ => false)
  (* only steps below 1E~12 are acceptable here *)
  val rs = O.minimize (fn [x] => 1.0E12 * x * x | _ => raise Fail "dim")
             (SOME (List.map (fn x => 2.0E12 * x))) { x0 = [1.0], iters = 1000, tol = 1E~8 }
  val () = checkBool "minimize on a very steep bowl" (true, #converged rs)
  val rw = O.minimize square (SOME (List.map (fn x => ~2.0 * x)))
             { x0 = [1.0], iters = 50, tol = 1E~8 }
  val () = checkInt "minimize stops at the first failed search" (0, #iters rw)
  val () = checkBool "and reports no convergence" (false, #converged rw)
in Harness.run () end end
