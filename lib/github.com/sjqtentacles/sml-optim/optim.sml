structure Optim :> OPTIM =
struct
  type vec = real list
  fun rosenbrock [x,y] = Math.pow (1.0-x,2.0) + 100.0*Math.pow (y-x*x,2.0)
    | rosenbrock _ = raise Fail "rosenbrock expects a 2-vector"
  fun add a b = ListPair.map (fn (x,y) => x+y) (a,b)
  fun scale s v = List.map (fn x => s*x) v
  fun gd (_ : vec -> real) (grad : vec -> vec) (x0 : vec) (step : real) (n : int) : vec =
    let fun loop (x : vec, i : int) = if i=0 then x else loop (add x (scale (~step) (grad x)), i-1)
    in loop (x0, n) end
  (* Nelder-Mead downhill-simplex minimisation.

     `simplex0` must hold dim+1 distinct vertices for a dim-dimensional
     problem.  `tol` is the convergence threshold on the spread of objective
     values across the simplex.  Standard coefficients are used: reflection 1,
     expansion 2, contraction 1/2, shrink 1/2.  Returns the best vertex. *)
  fun nelderMead (f : vec -> real) (simplex0 : vec list) (tol : real) : vec =
    let
      val maxIter = 1000
      fun vadd a b = ListPair.map (fn (x,y) => x + y) (a, b)
      fun vsub a b = ListPair.map (fn (x,y) => x - y) (a, b)
      fun vscale s v = List.map (fn x => s * x) v
      val dim = List.length (hd simplex0)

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

      fun loop s 0 = s
        | loop s iter =
          if spread s < tol then s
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

  fun numGrad f h x =
    List.tabulate (List.length x, fn i =>
      let
        val xs = Vector.fromList x
        fun bump d = List.tabulate (List.length x, fn j =>
                       if j = i then Vector.sub (xs, j) + d else Vector.sub (xs, j))
      in (f (bump h) - f (bump (~h))) / (2.0 * h) end)

  fun lineSearch f g c x dir { t0, tmin } =
    let
      val fx = f x
      val slope = vdot g dir            (* directional derivative; < 0 for descent *)
      fun go t =
        if t < tmin then t
        else if f (vadd x (vscale t dir)) <= fx + c * t * slope then t
        else go (t / 2.0)
    in go t0 end

  fun momentum f g { x0, lr, mu, iters, tol } =
    let
      val dim = List.length x0
      val z = List.tabulate (dim, fn _ => 0.0)
      fun loop (x, v, i) =
        if i >= iters then { x = x, value = f x, iters = i, converged = false }
        else
          let val gr = g x
          in
            if vnorm gr < tol
            then { x = x, value = f x, iters = i, converged = true }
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
        if t >= iters then { x = x, value = f x, iters = t, converged = false }
        else
          let val gr = g x
          in
            if vnorm gr < tol
            then { x = x, value = f x, iters = t, converged = true }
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
      val g = case gOpt of SOME g => g | NONE => numGrad f 1.0E~6
      fun loop (x, i) =
        if i >= iters then { x = x, value = f x, iters = i, converged = false }
        else
          let val gr = g x
          in
            if vnorm gr < tol
            then { x = x, value = f x, iters = i, converged = true }
            else
              let
                val dir = vscale (~1.0) gr        (* steepest descent *)
                val t = lineSearch f gr 1.0E~4 x dir { t0 = 1.0, tmin = 1.0E~12 }
                val x' = vadd x (vscale t dir)
              in loop (x', i + 1) end
          end
    in loop (x0, 0) end
end
