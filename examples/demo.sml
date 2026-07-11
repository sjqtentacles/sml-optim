(* demo.sml - minimize two small fixed convex/non-convex test functions with
   several of the library's optimizers, all from literal fixed starting
   points. Deterministic: identical output on every run and both compilers.
   Real output uses a fixed digit count and normalizes negative zero, since
   MLton and Poly/ML disagree on printing whole-number reals via
   Real.toString. *)

structure Op = Optim

fun fmtR x =
  let val x' = if Real.== (x, 0.0) then 0.0 else x
  in Real.fmt (StringCvt.FIX (SOME 6)) x' end
fun fmtVec v = "[" ^ String.concatWith ", " (List.map fmtR v) ^ "]"

(* A simple convex bowl with known minimum (3, ~2), value 0. *)
fun bowl [x,y] = (x-3.0)*(x-3.0) + (y+2.0)*(y+2.0)
  | bowl _ = raise Fail "bowl expects a 2-vector"
fun gradBowl [x,y] = [2.0*(x-3.0), 2.0*(y+2.0)]
  | gradBowl _ = raise Fail "gradBowl expects a 2-vector"

val x0 = [0.0, 0.0]

val () = print "Bowl f(x,y) = (x-3)^2 + (y+2)^2, known minimum (3, -2):\n\n"

val () = print ("  numGrad at (1,1)    = " ^ fmtVec (Op.numGrad bowl 1.0E~6 [1.0,1.0]) ^ "\n")
val () = print ("  gradBowl at (1,1)   = " ^ fmtVec (gradBowl [1.0,1.0]) ^ "\n")

val g0 = gradBowl x0
val dir0 = List.map (fn gi => ~gi) g0
val t0 = Op.lineSearch bowl g0 1.0E~4 x0 dir0 { t0 = 1.0, tmin = 1.0E~12 }
val () = print ("  lineSearch step from (0,0) along -grad = " ^ fmtR t0 ^ "\n")

val gdX = Op.gd bowl gradBowl x0 0.1 50
val () = print ("\n  gd (step 0.1, 50 iters)      -> x = " ^ fmtVec gdX
                ^ ", f = " ^ fmtR (bowl gdX) ^ "\n")

val momR = Op.momentum bowl gradBowl { x0 = x0, lr = 0.1, mu = 0.8, iters = 200, tol = 1.0E~10 }
val () = print ("  momentum (lr .1 mu .8)       -> x = " ^ fmtVec (#x momR)
                ^ ", f = " ^ fmtR (#value momR)
                ^ ", iters = " ^ Int.toString (#iters momR)
                ^ ", converged = " ^ Bool.toString (#converged momR) ^ "\n")

val adamR = Op.adam bowl gradBowl
              { x0 = x0, lr = 0.1, beta1 = 0.9, beta2 = 0.999, eps = 1.0E~8
              , iters = 500, tol = 1.0E~10 }
val () = print ("  adam (lr .1)                 -> x = " ^ fmtVec (#x adamR)
                ^ ", f = " ^ fmtR (#value adamR)
                ^ ", iters = " ^ Int.toString (#iters adamR)
                ^ ", converged = " ^ Bool.toString (#converged adamR) ^ "\n")

val minR = Op.minimize bowl NONE { x0 = x0, iters = 200, tol = 1.0E~8 }
val () = print ("  minimize (line search, numGrad) -> x = " ^ fmtVec (#x minR)
                ^ ", f = " ^ fmtR (#value minR)
                ^ ", iters = " ^ Int.toString (#iters minR)
                ^ ", converged = " ^ Bool.toString (#converged minR) ^ "\n")

val () = print "\nRosenbrock f(x,y) = (1-x)^2 + 100(y-x^2)^2, known minimum (1,1):\n\n"

val simplex0 = [[0.0,0.0], [1.0,0.0], [0.0,1.0]]
val nmX = Op.nelderMead Op.rosenbrock simplex0 1.0E~10
val () = print ("  nelderMead (simplex at origin) -> x = " ^ fmtVec nmX
                ^ ", f = " ^ fmtR (Op.rosenbrock nmX) ^ "\n")
