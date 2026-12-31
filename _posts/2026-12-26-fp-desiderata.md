---
title: "FP Desiderata"
author: avishek
usemathjax: true
mermaid: false
tags: ["Functional Programming", "Lisp", "Haskell", "Programming Patterns"]
draft: false
---

_This is an evolving collection of useful tips and tricks when thinking about Functional Programming constructs._

* TOC
{:toc}

## Continuation Order

If you have `'[1 2 3 4 ...]`, and want to build out continuations such that they are triggered in the reverse order:

```racket
(define cps-rev (λ(combine inner xs)
                (cond
                    ((null? xs) inner)
                    (else
                        (cps-rev combine (λ(remainder-combined)
                                        (inner (combine (car xs) remainder-combined))
                                     )
                             (cdr xs)))))) 
```

Run the above using:

```racket
((cps-rev (lambda(x acc) (+ acc x)) (lambda(x) x) '(1 2 3 4 5)) 0)
```

- Note the shape, each recursion creates a new box around the previous box, so the function box needs to be passed into each new recursion level.
- Note that at any level of recursion, `inner` is always the current outermost box. The original `inner` passed from outside is the innermost function box, and the last one to be invoked, since execution starts from the outermost continuation box.

To build out continuations which trigger in the same order as the original list:

```racket
(define cps-fwd
    (λ(combine last ls)
        (cond
            ((null? ls) last)
            (else
                (let ((hole (cps-fwd combine last (cdr ls))))
                    (λ(previous-combined)
                        (hole (combine (car ls) previous-combined))))))))
```

Run the above using:
```racket
((cps-fwd (lambda(x acc) (+ acc x)) (lambda(x) x) '(1 2 3 4 5)) 0)
```

- Note the shape, every new level of recursion has to nest inside the current level of recursion, so each continuation has a hole which cascades to call all succeeding holes inside the current continuation.
- Note that at all levels of recursion, `last` is always static, i.e., the terminator function to be invoked at the end of the continuation chain.

Compare the above with the Haskell version:

```haskell
foldlCPS::(a -> b -> b) -> (b -> b) -> [a] -> (b -> b)
foldlCPS f core [] = core
foldlCPS f core (x:xs) = let hole = foldlCPS f core xs in
                                    \acc -> hole (f x acc)

foldlCPS2 f = foldr (\x hole -> \acc -> hole (f x acc))
```

Note that `foldr` does the recursive part of the expanded version, i.e., when it does `combine x (foldr f acc xs)`, the `(foldr f acc xs)` is equivalent to `foldlCPS f core xs`, which is equivalent to `(cps-fwd combine last (cdr ls))`, which is the `hole`. The `foldr`'s function argument form is like if we had written this in Racket:

```racket
(define cps-fwd
    (λ(combine last ls)
        (cond
            ((null? ls) last)
            (else
                (let (
                        (hole (cps-fwd combine last (cdr ls)))
                        (x (car ls))
                     )
                        (λ(previous-combined)
                            (hole (combine x previous-combined))))))))
```

or if we had written this in Haskell, we can show that the expanded version can basically be refactored into `foldr`.

### Step 1

```haskell
foldlCPSRefactor::(a -> b -> b) -> (b -> b) -> [a] -> (b -> b)
foldlCPSRefactor f core [] = core
foldlCPSRefactor f core (x:xs) = let hole = foldlCPSRefactor f core xs
                                     h = x in
                                    ((\current rest -> 
                                        \acc -> rest (f current acc)) h hole)
```

### Step 2

```haskell
foldlCPSRefactor::(a -> b -> b) -> b -> [a] -> b
foldlCPSRefactor f core [] = core
foldlCPSRefactor f core (x:xs) = let hole = foldlCPSRefactor f core xs
                                     h = x in
                                        (f h hole)
folderol f = foldlCPSRefactor (\current rest -> \acc -> rest (f current acc))
```

### Step 3

```haskell
foldlCPSRefactor::(a -> b -> b) -> b -> [a] -> b
foldlCPSRefactor f core [] = core
foldlCPSRefactor f core (x:xs) = f x (foldlCPSRefactor f core xs)
folderol f = foldlCPSRefactor (\current rest -> \acc -> rest (f current acc))
```

At this point, `foldlCPSRefactor` is basically the definition of `foldr`.

## Poor Man's `yield`

```racket
#lang racket

(define double-cps
  (λ(combine xs)
    (cond
      ((null? xs) (λ(so-far)
                    (cons 
                      (λ() so-far)
                      (λ() '()))))
      (else 
        (λ(so-far)
          (cons (λ()
                  (printf "Doubling: ~a\n" (car xs))
                  (combine so-far (car xs))
                )
                (λ()
                  (let ((hole (double-cps combine (cdr xs))))
                    (hole (combine so-far (car xs)))
                  ))))))))

(define append-ds
  (λ(so-far x)
    (λ(tail) (so-far (cons (* 2 x) tail)))))

;; Run it like: (define c ((double-cps append-ds '(1 2 3 4)) (lambda(t) t)))
```

When you get `c`, it will contain two functions: one which returns the result of the current step, and the other one gives you the next step to run.

## State Monoid

- Applicatives assume that the LHS wrapped type is always `a -> b` (a function).
- Applicatives have to be able to work with any `a`, `b`.

- Monoids assume that both LHS and RHS wrapped types are the same `a`.
- Monoids have type-specific `combine` for combining two values of type `a` into one.

Accordingly, the following is an example of a state monoid, where the custom `combine` operation is `++`.

```haskell
infixl 4 |%|
pureAcc = \bal -> ([], bal)
deposit amt = \bal -> (["Deposited"], bal + amt)
withdraw amt = \bal -> (["Withdrew"], bal - amt)

stf |%| stx = \s -> let (f, sf) = stf s
                        (x, sx) = stx sf
                    in (f ++ x, sx)
```
You can run the above with:
```haskell
(pureAcc |%| deposit 300 |%| withdraw 700 |%| withdraw 200) 1000
```

## A Statement about types

Type Constructors are just functions whose application creates type patterns, instead of evaluating something. Since they are functions, they are lazily evaluated to expand to only as much as is need to check a pattern. This allows for recursive type constructors.

```text
data Blah f a =  Stop a | B f (Blah f a)
     ^^^▲^^^^                  ^^^^^^^^
        │
        └──────────────────── Type Ctor (can be either Stop or a recursive B)
```
{: .diagram}

