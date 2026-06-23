structure Tests = struct open Harness structure O = Optim
fun grad [x,y] = [~2.0*(1.0-x) - 400.0*x*(y-x*x), 200.0*(y-x*x)]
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
  val nm2 = O.nelderMead bowl [[0.0,0.0],[1.0,0.0],[0.0,1.0]] 1E~12
  val () = checkRealTol 0.01 "bowl x~3"  (3.0,  List.nth (nm2, 0))
  val () = checkRealTol 0.01 "bowl y~-2" (~2.0, List.nth (nm2, 1))
in Harness.run () end end
