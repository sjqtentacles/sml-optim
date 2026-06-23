signature OPTIM =
sig
  type vec = real list
  val rosenbrock : vec -> real
  val gd : (vec -> real) -> (vec -> vec) -> vec -> real -> int -> vec
  val nelderMead : (vec -> real) -> vec list -> real -> vec
end
