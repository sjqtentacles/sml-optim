structure Optim :> OPTIM =
struct
  type vec = real list
  fun rosenbrock [x,y] = Math.pow (1.0-x,2.0) + 100.0*Math.pow (y-x*x,2.0)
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
end
