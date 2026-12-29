structure Optim :> OPTIM =
struct
  type vec = real list

  exception Dimension of string

  (* The vector helpers below use `ListPair.map`, which truncates to the
     shorter list, so lengths are checked once where a vector comes in. *)
  fun checkDim who (n, v : vec) =
    if List.length v = n then ()
    else raise Dimension (who ^ ": expected length " ^ Int.toString n
                          ^ ", got " ^ Int.toString (List.length v))
  (* The caller's gradient at x, checked to have the length of x. *)
  fun gradAt who (g : vec -> vec) (x : vec) : vec =
    let val gr = g x
        val () = checkDim (who ^ ": gradient") (List.length x, gr)
    in gr end

  fun rosenbrock [x,y] = Math.pow (1.0-x,2.0) + 100.0*Math.pow (y-x*x,2.0)
    | rosenbrock _ = raise Fail "rosenbrock expects a 2-vector"
  fun add a b = ListPair.map (fn (x,y) => x+y) (a,b)
  fun scale s v = List.map (fn x => s*x) v
  fun gd (_ : vec -> real) (grad : vec -> vec) (x0 : vec) (step : real) (n : int) : vec =
    let fun loop (x : vec, i : int) = if i<=0 then x
                                   else loop (add x (scale (~step) (gradAt "gd" grad x)), i-1)
    in loop (x0, n) end
  (* Nelder-Mead downhill-simplex minimisation.

     `simplex0` should hold dim+1 distinct vertices for a dim-dimensional
     problem; fewer raise `Dimension`, more are used as they are.  `tol` is the convergence
     threshold on the spread of objective values across the simplex.  Equal
     objective values alone do not mean convergence (the vertices may straddle
     the minimum), so every vertex must also lie within sqrt tol of the first
     one, relative to that vertex's size when it exceeds 1.  Standard
     coefficients are used: reflection 1, expansion 2, contraction 1/2,
     shrink 1/2.  Returns the best vertex. *)
  fun nelderMead (f : vec -> real) (simplex0 : vec list) (tol : real) : vec =
    let
      val maxIter = 1000
      fun vadd a b = ListPair.map (fn (x,y) => x + y) (a, b)
      fun vsub a b = ListPair.map (fn (x,y) => x - y) (a, b)
      fun vscale s v = List.map (fn x => s * x) v
      val dim = case simplex0 of
                    [] => raise Dimension "nelderMead: empty simplex"
                  | p :: _ => List.length p
      val () = List.app (fn p => checkDim "nelderMead: vertex" (dim, p)) simplex0
      val () = if List.length simplex0 > dim then ()
               else raise Dimension ("nelderMead: expected at least "
                                     ^ Int.toString (dim + 1) ^ " vertices, got "
                                     ^ Int.toString (List.length simplex0))

      fun insort (x as (_, fx)) [] = [x]
        | insort (x as (_, fx)) ((y as (_, fy)) :: ys) =
            if fx <= fy then x :: y :: ys else y :: insort x ys
      fun sortS s = List.foldl (fn (x, acc) => insort x acc) [] s

      fun eval p = (p, f p)

      (* centroid of the given points (the simplex minus its worst vertex) *)
      fun centroid pts =
        let val z = List.tabulate (dim, fn _ => 0.0)
            val s = List.foldl (fn (p, acc) => vadd acc p) z pts
        in vscale (1.0 / real (List.length pts)) s end

      fun spread s =
        let val fs = List.map #2 s
        in List.foldl Real.max (~1.0E300) fs - List.foldl Real.min (1.0E300) fs end

      val xtol = if tol > 0.0 then Math.sqrt tol else 0.0
      fun normInf v = List.foldl (fn (a, m) => Real.max (Real.abs a, m)) 0.0 v
      fun small s =
        let val p0 = #1 (hd s)
            val lim = xtol * Real.max (1.0, normInf p0)
        in List.all (fn (p, _) => normInf (vsub p p0) <= lim) s end

      fun loop s 0 = s
        | loop s iter =
          if dim = 0 orelse (spread s < tol andalso small s) then s
          else
          let
            val sorted = sortS s                 (* ascending: best first *)
            val m      = List.length sorted
            val (bp, bf) = hd sorted
            val (wp, wf) = List.last sorted
            val (_, swf) = List.nth (sorted, m - 2)   (* second-worst f *)
            val rest = List.take (sorted, m - 1)      (* all but the worst *)
            val cen  = centroid (List.map #1 rest)
            val (rp, rf) = eval (vadd cen (vsub cen wp))       (* reflection *)
            val next =
              if rf < bf then
                let val (ep, ef) = eval (vadd cen (vscale 2.0 (vsub cen wp)))  (* expand *)
                in if ef < rf then rest @ [(ep, ef)] else rest @ [(rp, rf)] end
              else if rf < swf then
                rest @ [(rp, rf)]
              else
                let val (cp, cf) = eval (vadd cen (vscale 0.5 (vsub wp cen)))  (* contract *)
                in
                  if cf < wf then rest @ [(cp, cf)]
                  else List.map (fn (p, _) =>                                  (* shrink *)
                         eval (vadd bp (vscale 0.5 (vsub p bp)))) sorted
                end
          in loop next (iter - 1) end

      val final = loop (List.map eval simplex0) maxIter
    in
      #1 (hd (sortS final))
    end

  type result = { x : vec, value : real, iters : int, converged : bool }

  (* --- small vector helpers --- *)
  fun vadd a b = ListPair.map (fn (x,y) => x + y) (a, b)
  fun vsub a b = ListPair.map (fn (x,y) => x - y) (a, b)
  fun vscale s v = List.map (fn x => s * x) v
  fun vdot a b = List.foldl (op +) 0.0 (ListPair.map (fn (x,y) => x * y) (a, b))
  fun vnorm v = Math.sqrt (vdot v v)

  (* Central differences; for a coordinate xi, `stepOf xi` is the step and the
     distance between the two points. *)
  fun diffGrad f stepOf x =
    let val xs = Vector.fromList x
        val n = Vector.length xs
    in
      List.tabulate (n, fn i =>
        let
          val (h, width) = stepOf (Vector.sub (xs, i))
          fun bump d = List.tabulate (n, fn j =>
                         if j = i then Vector.sub (xs, j) + d else Vector.sub (xs, j))
        in (f (bump h) - f (bump (~h))) / width end)
    end

  fun numGrad f h x = diffGrad f (fn _ => (h, 2.0 * h)) x

  (* Step 1E~6, except that beyond 1E7 it grows with the coordinate, to stay
     well above one ulp of it (below that the difference is a false zero). It
     is kept that small because `f` may vary quickly at a large coordinate, so
     the distance is taken after rounding. *)
  fun numGradRel f x =
    diffGrad f (fn xi =>
      let val h = Real.max (1.0E~6, 1.0E~13 * Real.abs xi)
      in (h, (xi + h) - (xi - h)) end) x

  fun lineSearch f g c x dir { t0, tmin } =
    let
      val () = checkDim "lineSearch: gradient" (List.length x, g)
      val () = checkDim "lineSearch: direction" (List.length x, dir)
      val fx = f x
      val slope = vdot g dir            (* directional derivative; < 0 for descent *)
      fun go t =
        (* 0.0 = no acceptable step; also ends the search when `tmin` <= 0,
           or `t` is not a positive finite number *)
        if not (t > 0.0 andalso t >= tmin andalso t < Real.posInf) then 0.0
        else if f (vadd x (vscale t dir)) <= fx + c * t * slope then t
        else go (t / 2.0)
    in go t0 end

  fun momentum f g { x0, lr, mu, iters, tol } =
    let
      val dim = List.length x0
      val z = List.tabulate (dim, fn _ => 0.0)
      fun loop (x, v, i) =
          let val gr = gradAt "momentum" g x
          in
            if vnorm gr < tol
            then { x = x, value = f x, iters = i, converged = true }
            else if i >= iters
            then { x = x, value = f x, iters = i, converged = false }
            else
              let val v' = vsub (vscale mu v) (vscale lr gr)   (* mu*v - lr*grad *)
                  val x' = vadd x v'
              in loop (x', v', i + 1) end
          end
    in loop (x0, z, 0) end

  fun adam f g { x0, lr, beta1, beta2, eps, iters, tol } =
    let
      val dim = List.length x0
      val z = List.tabulate (dim, fn _ => 0.0)
      fun loop (x, m, v, t) =
          let val gr = gradAt "adam" g x
          in
            if vnorm gr < tol
            then { x = x, value = f x, iters = t, converged = true }
            else if t >= iters
            then { x = x, value = f x, iters = t, converged = false }
            else
              let
                val tp1 = t + 1
                val m' = vadd (vscale beta1 m) (vscale (1.0 - beta1) gr)
                val v' = vadd (vscale beta2 v)
                              (vscale (1.0 - beta2) (List.map (fn gi => gi * gi) gr))
                val bc1 = 1.0 - Math.pow (beta1, real tp1)
                val bc2 = 1.0 - Math.pow (beta2, real tp1)
                val step = ListPair.map
                             (fn (mi, vi) =>
                                lr * (mi / bc1) / (Math.sqrt (vi / bc2) + eps))
                             (m', v')
                val x' = vsub x step
              in loop (x', m', v', tp1) end
          end
    in loop (x0, z, z, 0) end

  fun minimize f gOpt { x0, iters, tol } =
    let
      val g = case gOpt of SOME g => g | NONE => numGradRel f
      fun loop (x, i) =
          let val gr = gradAt "minimize" g x
          in
            if vnorm gr < tol
            then { x = x, value = f x, iters = i, converged = true }
            else if i >= iters
            then { x = x, value = f x, iters = i, converged = false }
            else
              let
                val dir = vscale (~1.0) gr        (* steepest descent *)
                val t = lineSearch f gr 1.0E~4 x dir { t0 = 1.0, tmin = 1.0E~13 }
              in
                (* no step decreases f: every later iteration would repeat
                   the same failed search *)
                if t > 0.0 then loop (vadd x (vscale t dir), i + 1)
                else { x = x, value = f x, iters = i, converged = false }
              end
          end
    in loop (x0, 0) end
end
