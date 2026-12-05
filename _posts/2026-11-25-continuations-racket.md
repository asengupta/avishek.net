---
title: "Continuation Passing Style in Lisp, Computation Order, and Difference Lists"
author: avishek
usemathjax: true
mermaid: false
tags: ["Continuations", "Lambda Calculus", "Lisp", "Racket"]
draft: false
---

*In this post, we build up Continuation Passing Style (CPS) from scratch in Racket, starting from basic addition and working up to recursion over nested lists. Along the way, we introduce a "boxes within boxes" mental model which can help you visualise and plan how a chain of continuations is built up and then unwound. We finish by looking at how writing code in this way is a useful technique in programming language engineering, from early exits to how compilers represent control flow.*

## Contents

- [Introduction](#introduction)
- [A simple addition, and chaining without return values](#a-simple-addition-and-chaining-without-return-values)
- [Recursive construction of continuations by hand](#recursive-construction-of-continuations-by-hand)
- [Boxes within boxes](#boxes-within-boxes)
- [Recursive construction of continuations, automated](#recursive-construction-of-continuations-automated)
- [List operations using continuations](#list-operations-using-continuations)
- [Nested list operations](#nested-list-operations)
- [Computation Order](#computation-order)
- [Interlude: Difference Lists](#interlude-difference-lists)
- [Back to Computation Order](#back-to-computation-order)
- [Why Continuations?](#why-continuations)

# Introduction

Every function call answers two questions: what to compute, and what to do with the result afterwards. Ordinarily, the second question is answered implicitly: the function returns, and its caller picks up where it left off. That "what to do next with this value" is called the **continuation** of the call, representing the "rest of the computation".

In **Continuation Passing Style (CPS)**, we make the continuation explicit. A function never returns its result to its caller; instead, it takes an extra argument, a function which we will call `next`, and calls it with the result. Every function in this post whose name ends in `-cc` (as in *current continuation*) is written this way.

Code written like this feels odd at first, so rather than start with theory, we will get there by setting ourselves a constraint and following where it leads.

**NOTE:** These examples assume you have defined `atom?` like so:

```racket
(define atom? (λ (x) (not (or (pair? x) (null? x)))))
```

# A simple addition, and chaining without return values

Let's start with something simple: addition. We can write an expression like so:

```racket
(+ 1 (+ 2 3))
```

This gives us 6. What is the sequence of function calls? Let's break it down, assigning intermediate names to the results:

```racket
(define 2plus3 (+ 2 3))
(define 1plus2plus3 (+ 1 2plus3))
```

The inner `(+ 2 3)` is evaluated first and its *result* assigned to `2plus3`; then 1 is added to it.

Let's set ourselves a little challenge: we want the same result, but we are not allowed to use the results of functions, i.e., both inputs and outputs can only be passed through the function arguments. This means that `2plus3` cannot return 5; it needs some way to pass that 5 to the next operation, which is `(+ 1)`. How can we do that?

The obvious solution is to pass `(λ(r) (+ 1 r))` as the next step; but we cannot use the `+` function for this, since `+` always returns its result and has no way to hand that result on to a next operation. So, let us define our own version of addition, which does this. Call it `add-cc`:

```racket
(define add-cc
    (λ(lhs rhs next)
        (next (+ lhs rhs))
    )
)
```

With this, we can rewrite our original addition as follows:

```racket
(add-cc 2 3 (λ(r) (+ 1 r)))
```

But why stop there? Even the passed-in lambda could be written using `add-cc`, like so:

```racket
(add-cc 2 3 (λ(r1) (add-cc 1 r1 (λ(r2) ???? ))))
```

Well, what do we pass in as the last lambda? Why, the next operation of course. In this case, there is no next operation, so for convenience, we can pass in an identity function `(λ(r2) r2)`, so that we get:

```racket
(add-cc 2 3 (λ(r1) (add-cc 1 r1 (λ(r2) r2))))
```

We get the same result 6. What we have done is write the essence of a continuation. Programming in the continuation style implies writing functions which never use a return value; they simply call the next function that needs to be invoked. This also implies (as the example above shows) that functions know what their next step is, usually through a parameter pointing to the next step.

# Recursive construction of continuations by hand

We automate sequences of operations all the time, for example when we perform recursion. Take the example of summing the first n natural numbers. Let's first define a curried `+.`, because `+` by itself does not have a curried version in Racket, and I need that version to illustrate a point (a single `(+ 1)` in Racket does not return a curried function). Racket's `curry` can do this, but I want to be explicit in these examples, and stick to basic Lisp.

```racket
(define +.
    (λ(lhs)
        (λ(rhs)
            (+ lhs rhs)
        )
    )
)
```

```racket
(define sum-n 
    (λ(n) 
        (cond 
            ((zero? n) 0) 
            (else ((+. n) (sum-n (sub1 n))))
        )
    )
)
```

For an example run of `(sum-n 3)`, the structure ends up being:

```racket
((+. 3) ((+. 2) ((+. 1) 0)))
```

Let's write `sum-n` such that it does not use its return values for any computations. We will build it step by step. To start off, let us define a curried version of `add-cc`, decomposing all the arguments, like so:

```racket
(define add-n-cc
  (λ(lhs)
    (λ(next)
      (λ(rhs)
        (next (+ lhs rhs))
      )
    )
  )
)

(define add-1-cc (add-n-cc 1))
(define add-2-cc (add-n-cc 2))
(define add-3-cc (add-n-cc 3))
```

Each of the above `add-1-cc`, `add-2-cc`, and `add-3-cc` defines a function which takes in a `next` and the right hand side of the addition which is needed to complete the computation. The order of the arguments matters: `next` comes before `rhs` because we wire up the chain of operations first, and only supply the value to compute with at the very end.

What is the following expression equivalent to?

```racket
(add-1-cc (add-2-cc (add-3-cc (λ(x) x))))
```

This fills up the `next`-shaped holes in each of the three `add-n-cc` variants, leaving only the innermost `λ(rhs)` functions of each nested inside each other. Performing substitution gives us the following:

```racket
    (λ(rhs-1)
        ((λ(rhs-2)
            ((λ(rhs-3)
                ((λ(x) x)
                (+ 3 rhs-3))
            ) (+ 2 rhs-2))
        ) (+ 1 rhs-1))
    )
```

Note that this does not actually give you the result immediately; the above is still a lambda, which has been built and primed, but not triggered. To run this, we need to invoke this with 0, the starting running total (0 is to addition what the empty list `'()` will be to `cons` later). Let's perform the substitution step-by-step to see what happens:

```racket
    ((λ(rhs-1)
        ((λ(rhs-2)
            ((λ(rhs-3)
                ((λ(x) x)
                (+ 3 rhs-3))
            ) (+ 2 rhs-2))
        ) (+ 1 rhs-1))
    ) 0)

=       ((λ(rhs-2)
            ((λ(rhs-3)
                ((λ(x) x)
                (+ 3 rhs-3))
            ) (+ 2 rhs-2))
        ) (+ 1 0))

=       ((λ(rhs-2)
            ((λ(rhs-3)
                ((λ(x) x)
                (+ 3 rhs-3))
            ) (+ 2 rhs-2))
        ) 1)

=       ((λ(rhs-3)
            ((λ(x) x)
            (+ 3 rhs-3))
        ) (+ 2 1))

=       ((λ(rhs-3)
            ((λ(x) x)
            (+ 3 rhs-3))
        ) 3)

=       ((λ(x) x)
        (+ 3 3))

=       ((λ(x) x) 6)
=       6
```

A few things to note:

- From the structural point of view, the last calculation is the innermost lambda, and it is the last to execute. The ordinary return-version of the recursive `sum-n` is structurally inverted (`((+. 3) ((+. 2) ((+. 1) 0)))`), but correspondingly, the innermost calculations run first.
- The ordinary return version needs the 0 at the time of writing the expression: `((+. 3) ((+. 2) (+. 1)))` is an error. To delay it, you have to wrap it in a lambda by hand, as in `(λ(x) ((+. 3) ((+. 2) ((+. 1) x))))`. The continuation version is delayed by construction: `(add-1-cc (add-2-cc (add-3-cc (λ(x) x))))` is already a function waiting for its 0, because every `next`-shaped hole has been filled but the `rhs` has not.

This manual construction of the sum of 1, 2, 3 is the first step towards building the recursive definition in the Continuation Passing Style. In fact, this nested expression is exactly the stack of pending additions that `sum-n 3` would build, written out by hand as a value: `add-1-cc` plays the part of the top of the stack, which finishes first, and `add-3-cc` the bottom. But before moving to building the recursive version, I want to share the mental model that helped me build intuition for this.

# Boxes within boxes

Picture the lambda as a box. If you are from an OO background, think of it as an object with a method and some state in it. The state is what is already in the box, i.e., the box does not depend upon anything outside to know the values of its state. This state is put in the box the moment it is constructed.

This box is inert, and does nothing unless the method in it is invoked. The computation the method does depends upon both the state of the box and the arguments to the method. Thus, the computation is dependent upon some things specified at construction time, and some things specified at execution time. `(add-1-cc next)` is one such box. It has some state which is specified at construction time, the `lhs` 1, and `next` (which is the big s-expression following `add-1-cc` in `(add-1-cc (add-2-cc (add-3-cc (λ(x) x))))`) when it is defined. Seen this way, the construction `(add-1-cc (add-2-cc (add-3-cc (λ(x) x))))` is effectively a set of boxes within boxes. Each box has two items as its state: the `lhs` value and a smaller box (the `next` lambda).

To make this more explicit, this is what the boxes contain:

- Innermost box (identity): `(λ(x) x)`
- Box 3 (`(add-3-cc (λ(x) x))`): `lhs=3` and `next`= `(λ(x) x)`
- Box 2 (`(add-2-cc (add-3-cc (λ(x) x)))`): `lhs=2` and `next`= `(add-3-cc (λ(x) x))`
- Box 1 (`(add-1-cc (add-2-cc (add-3-cc (λ(x) x))))`): `lhs=1` and `next`= `(add-2-cc (add-3-cc (λ(x) x)))`

When the outermost box is triggered, it "unlocks" the immediate box inside it by calling it with the result the outermost box computes. This is the execution trace in words:

- When box 1 is triggered with 0, it sums 0 and its `lhs`=1, and calls its `next` (unlocks box 2) with 1.
- Box 2 is triggered with 1, it sums 1 and its `lhs`=2, and calls its `next` (unlocks box 3) with 3.
- Box 3 is triggered with 3, it sums 3 and its `lhs`=3, and calls its `next` (unlocks the innermost box) with 6.
- The innermost box receives 6, and simply returns 6.

**Another intuitive way of thinking of this construction is as a set of nested decorators.** Each decorator adds its own `lhs` to the value it receives, and passes the result to the box it wraps.

**Important note:** The boxes in the diagram below are labelled `add-1-cc`, `add-2-cc`, etc., but it may be slightly misleading. In reality, the `add-1-cc` box is `add-1-cc` plus the `next` injected into it, resulting in a curried version of `add-n-cc` with `lhs` and `next` fixed; `add-1-cc`, in contrast, only has its `lhs` fixed.

```
              0
              │
╭─────────────▼── add-1-cc next· lhs = 1 ──────────────╮
│             0 + 1 = 1                                │
│             │ next(1)                                │
│             │                                        │
│  ╭──────────▼── add-2-cc next· lhs = 2 ───────────╮  │
│  │          1 + 2 = 3                             │  │
│  │          │ next(3)                             │  │
│  │          │                                     │  │
│  │  ╭───────▼── add-3-cc next· lhs = 3 ────────╮  │  │
│  │  │       3 + 3 = 6                          │  │  │
│  │  │       │ next(6)                          │  │  │
│  │  │       │                                  │  │  │
│  │  │  ╭────▼── λ(x) x · identity ──────────╮  │  │  │
│  │  │  │    returns 6                       │  │  │  │
│  │  │  ╰────────────────────────────────────╯  │  │  │
│  │  ╰──────────────────────────────────────────╯  │  │
│  ╰────────────────────────────────────────────────╯  │
╰──────────────────────────────────────────────────────╯
              │
              ▼
              6
```
{: .diagram}

# Recursive construction of continuations, automated

Having seen how the box unlocking works when constructed manually, we now have all the pieces to recursively construct `sum-n-cc` such that it gives us the same "boxes-within-boxes" artifact as above.

```racket
(define sum-n-cc
  (λ(n next)
    (cond
      ((zero? n) (next 0))
      (else
        (sum-n-cc (sub1 n)
          (λ(running-total)
            (next (+ n running-total))
          )
        )
      )
    )
  )
)
```

For thoroughness and comparison with the manual construction, let's trace `(sum-n-cc 3 I)` by hand, where I have denoted the identity function by `I`.

```racket
(sum-n-cc 3 I)

= (sum-n-cc 2
    (λ(total-3) (I (+ 3 total-3)))
)

= (sum-n-cc 1
    (λ(total-2)
        ((λ(total-3) (I (+ 3 total-3)))
            (+ 2 total-2)
        )
    )
)

= (sum-n-cc 0
    (λ(total-1)
        ((λ(total-2)
            ((λ(total-3) (I (+ 3 total-3)))
                (+ 2 total-2)
            )) (+ 1 total-1)
        )
    )
)

= ((λ(total-1)
    ((λ(total-2)
        ((λ(total-3) (I (+ 3 total-3)))
            (+ 2 total-2)
        )) (+ 1 total-1)
    )
) 0)
```

Compare the above construction with the handmade construction we did earlier, reproduced below (I have replaced the identity with `I` and reformatted the code to better bring out the sameness):

```racket
((λ(rhs-1)
    ((λ(rhs-2)
        ((λ(rhs-3) (I (+ 3 rhs-3)))
            (+ 2 rhs-2)
        )) (+ 1 rhs-1)
    )
) 0)
```

As you can see, they are exactly the same, save for the variable names. Thus, we can conclude that the recursive construction reproduces the handmade construction with more generality.

Every call to `sum-n-cc` with a value `n` wraps the current `next` lambda into a new lambda (box, decorator, etc.), and recursively calls `sum-n-cc` with this new wrapping lambda and `n - 1`, until `n` reaches 0; at which point the current lambda is triggered with a 0.

**Recognise that the unnamed lambda in `sum-n-cc` is the same as the innermost lambda in `add-n-cc`.** In the manual recursion example, the values for `lhs` and `next` came from the wiring we did by hand; here, they are both wired in by the parameters of the recursive function, `n` and `next`.

Keep in mind that the actual recursive function `sum-n-cc` is simply there for the construction of the nested lambdas. Only the lambdas are the boxes within boxes; **the recursive function is just the builder of the nested boxes**. The other important thing to note is that **the constructor function is recursive and uses return values of function calls itself; it is the final execution structure that does not return its results**.

# List operations using continuations

The same pattern works for lists. Here is an ordinary function which doubles every element of a list:

```racket
(define double
    (λ(ls)
        (cond
            ((null? ls) '())
            (else (cons (* 2 (car ls)) (double (cdr ls))))
        )
    )
)
```

Its continuation-passing version follows the same recipe as `sum-n-cc`: instead of `cons`ing onto the result of the recursive call, we pass the recursive call a lambda which does the `cons`ing and hands the result to `next`.

```racket
(define double-cc
    (λ(ls next)
        (cond
            ((null? ls) (next '()))
            (else 
                (double-cc (cdr ls)
                    (λ(rest)
                        (next (cons (* 2 (car ls)) rest))
                    )
                )
            )
        )
    )
)
```

This works when you run, say:

```racket
(double-cc '(1 2 3) (λ(x) x))
```

Let's trace a few steps by hand. For convenience, I'll denote `(λ(x) x)` by `I`. First, the construction:

```racket
(double-cc '(1 2 3) I)

= (double-cc '(2 3)
    (λ(rest-1) (I (cons (* 2 1) rest-1)))
)

= (double-cc '(3)
    (λ(rest-2)
        ((λ(rest-1) (I (cons (* 2 1) rest-1)))
            (cons (* 2 2) rest-2))
    )
)

= (double-cc '()
    (λ(rest-3)
        ((λ(rest-2)
            ((λ(rest-1) (I (cons (* 2 1) rest-1)))
                (cons (* 2 2) rest-2))
        )
            (cons (* 2 3) rest-3))
    )
)
```

The last step is the base case, so the entire expression gets triggered with `'()`.

```racket
    ((λ(rest-3)
        ((λ(rest-2)
            ((λ(rest-1) (I (cons (* 2 1) rest-1)))
                (cons (* 2 2) rest-2))
        )
            (cons (* 2 3) rest-3))
    ) '())
```

If we now start resolving the above expression, we get the following trace:

```racket
        ((λ(rest-2)
            ((λ(rest-1) (I (cons (* 2 1) rest-1)))
                (cons (* 2 2) rest-2))
        ) '(6))
=       ((λ(rest-1) (I (cons (* 2 1) rest-1)))
            '(4 6))
=       (I (cons (* 2 1) '(4 6)))
=       (I (cons 2 '(4 6)))
=       (I '(2 4 6))
=       '(2 4 6)
```

One thing worth noting is that in all these constructions, the execution always proceeds from the outermost box first. In the `sum-n-cc` example, the outermost box started with 1, so the calculation proceeded as `1+2+...`. In the `double-cc` example, the outermost box is the last element, therefore doubling starts from the last; at any level of the recursion, we `cons` the current (doubled) value to everything after it (which has already been doubled).

# Nested list operations

Let's pick another example. This time, we will enhance the `double` function to also work on nested lists. Written in the normal return-version fashion, this is fairly straightforward.

```racket
(define double-nested
    (λ(ls)
        (cond
            ((null? ls) '())
            ((atom? (car ls)) (cons (* 2 (car ls)) (double-nested (cdr ls))))
            (else (cons (double-nested (car ls)) (double-nested (cdr ls))))
        )
    )
)
```

```racket
(define double-nested-cc
    (λ(ls next)
        (cond
            ((null? ls) (next '()))
            ((atom? (car ls)) (double-nested-cc (cdr ls)
                                (λ(cdr-dbl)
                                    (next (cons (* 2 (car ls)) cdr-dbl))
                                )
                              )
            )
            (else (double-nested-cc (car ls)
                    (λ(car-dbl)
                        (double-nested-cc (cdr ls)
                            (λ(cdr-dbl)
                                (next (cons car-dbl cdr-dbl))
                            )
                        )
                    )
                )
            )
        )
    )
)
```

Compare `double-nested` and `double-nested-cc`:

- In `double-nested`, when the head is a list (not an atom), it is processed through `double-nested` independently, and the tail is also processed independently. The results are then `cons`ed together. These _could_ potentially be parallelised, because they do not depend upon each other.
- In `double-nested-cc`, the head is processed, and its `next` operation is the processing of the tail. This implies that the two operations are strictly serial in nature. Also note that `next` is only called once processing of both `car ls` and `cdr ls` has finished.

If it helps, think of the call on `car ls` as starting its own sub-computation: if it doesn't contain any lists itself, it proceeds like `double-cc`, and at the end calls the inner `cdr-dbl`-consuming boxes-within-boxes construction, which then triggers processing of the tail. Of course, if `car ls` itself contains lists, the `else` clause is again invoked recursively.

# Computation Order

Consider `double-cc` and its trace again.

```racket
(define double-cc
  (λ(ls next)
    (cond
      ((null? ls) (next '()))
      (else
        (double-cc (cdr ls)
          (λ(rest)
            (next (cons (* 2 (car ls)) rest))
          )
        )
      )
    )
  )
)
```

```racket
        ((λ(rest-2)
            ((λ(rest-1) (I (cons (* 2 1) rest-1)))
                (cons (* 2 2) rest-2))
        ) '(6))
=       ((λ(rest-1) (I (cons (* 2 1) rest-1)))
            '(4 6))
=       (I (cons (* 2 1) '(4 6)))
=       (I (cons 2 '(4 6)))
=       (I '(2 4 6))
=       '(2 4 6)
```

Notice the order of evaluation of the elements in the original list `'(1 2 3)`; it is reversed. Though put back together in the correct order, the evaluation is reversed, because that is the structure of the continuation stack that we built.

This is not a given; we can build whatever recursion stack we like: it depends upon how we combine the results of the recursion. To illustrate a different way to reassemble items with the same recursion stack, let's say we want to build a contrived `same-order-ls`, which rebuilds a list exactly in the same order as it was, atom by atom.

```racket
(define same-order-ls
  (λ(ls)
    (cond
      ((null? ls) '())
      (else (cons (car ls) (same-order-ls (cdr ls))))
    )
  )
)
```

Note its trace for `'(1 2 3)`:

```racket
(same-order-ls '(1 2 3))
(cons 1 (same-order-ls '(2 3)))
(cons 1 (cons 2 (same-order-ls '(3))))
(cons 1 (cons 2 (cons 3 (same-order-ls '())))) ;; Structure gets triggered here
(cons 1 (cons 2 (cons 3 '())))
'(1 2 3)
```

This works because `cons` prepends values to the front of the list.

To make `double-cc` compute in forward order, we will need to build up its result by adding to the *end* of a list, cheaply. That needs a short detour into a data structure called a **difference list**.

# Interlude: Difference Lists

To motivate difference lists, consider reversing a list. What if we wanted to reverse the list without an extra accumulator variable?

For reference, the extra accumulator version of `reverse-ls` goes like this:

```racket
(define reverse-ls
  (λ(ls)
    (letrec ((R
               (λ(ls reversed)
                 (cond
                   ((null? ls) reversed)
                   (else (R (cdr ls) (cons (car ls) reversed)))
                 )
               )
               )) (R ls '())
    )
  )
)
```

Without an accumulator, it's not straightforward, because we depend upon `cons` which prepends to a list only. What we'd like is a function which lets us append to a list. Of course, you can write an `append` function, but this gives us an opportunity to introduce a new data structure called a **difference list** which lets us append to the list in `O(1)`.

The difference list with elements `1`, `2`, and `3` looks like:

```racket
(define a-list (λ(tail) (cons 1 (cons 2 (cons 3 tail)))))
```

It is not an immediately resolved list; rather it is always a function, until the last moment, when you need to get to the final list. Appending to `a-list` is just a wrapping function call. Let's see what happens when we append `4`:

```racket
(λ(tail2) (a-list (cons 4 tail2)))
(λ(tail2) ((λ(tail) (cons 1 (cons 2 (cons 3 tail)))) (cons 4 tail2)))
(λ(tail2) (cons 1 (cons 2 (cons 3 (cons 4 tail2)))))
```
For simplicity, let's write a generic function `append-dls`:

```racket
(define append-dls
  (λ(dls a)
    (λ(tail) (dls (cons a tail)))
  )
)
```

Using difference lists, we can write our list reversal function as below:

```racket
(define reverse-dlist
  (λ(ls)
    (cond
      ((null? ls) (λ(x) x))
      (else (append-dls (reverse-dlist (cdr ls)) (car ls)))
    )
  )
)
```

Let's see what happens for `((reverse-dlist '(1 2 3)) '())`:

```racket
((reverse-dlist '(1 2 3)) '())
((λ(tail) ((reverse-dlist '(2 3)) (cons 1 tail))) '())
((reverse-dlist '(2 3)) (cons 1 '()))
((λ(tail) ((reverse-dlist '(3)) (cons 2 tail))) (cons 1 '()))
((reverse-dlist '(3)) (cons 2 (cons 1 '())))
((λ(tail) ((reverse-dlist '()) (cons 3 tail))) (cons 2 (cons 1 '())))
((reverse-dlist '()) (cons 3 (cons 2 (cons 1 '()))))
((λ(x) x) (cons 3 (cons 2 (cons 1 '()))))
(cons 3 (cons 2 (cons 1 '())))
'(3 2 1)
```

For comprehensiveness, here's the trace of the same-order build - the difference list version:

```racket
(define same-order-dlist
  (λ(ls)
    (cond
      ((null? ls) (λ(x) x))
      (else (λ(tail) (cons (car ls) ((same-order-dlist (cdr ls)) tail))))
    )
  )
)
```

This is its trace for `((same-order-dlist '(1 2 3)) '())`

```racket
((same-order-dlist '(1 2 3)) '())
((λ(tail) (cons 1 ((same-order-dlist '(2 3)) tail))) '())
(cons 1 ((same-order-dlist '(2 3)) '()))
(cons 1 ((λ(tail) (cons 2 ((same-order-dlist '(3)) tail))) '()))
(cons 1 (cons 2 ((same-order-dlist '(3)) '())))
(cons 1 (cons 2 ((λ(tail) (cons 3 ((same-order-dlist '()) tail))) '())))
(cons 1 (cons 2 (cons 3 ((same-order-dlist '()) '()))))
(cons 1 (cons 2 (cons 3 ((λ(x) x) '()))))
(cons 1 (cons 2 (cons 3 '())))
'(1 2 3)
```

# Back to Computation Order

How do difference lists help us compute `double-cc` in forward order? Let's break this down into two parts.

## Appending a new computation
Assume we already have a partially doubled difference list, like so:

```racket
(λ(tail) (cons (* 2 1) (cons (* 2 2) tail)))
```

Assume this is `so-far`. Then, to append `(* 2 3)` to `so-far`, we can write:

```racket
(λ(tail) (so-far (cons (* 2 3) tail)))
```

## Building the recursion structure

At any point in the recursion structure, we have `ls`. Assume this is non-empty; in that case, we want to build a structure like so:

```racket
(λ(so-far) (next???(append-dls so-far (* 2 (car ls))))) ;; (car ls) is the current element at the current recursion depth when building the continuation structure
```

What is `next???`? In the original reverse-order CPS computation example `next` was the function passed in at every level of the constructor function, but we cannot use that here. In that example, the outer box knew about `next` because that was the lambda constructed from the _preceding_ element, which came to it because the recursive build passed lambdas constructed from earlier elements to lambdas constructed from later elements. In this case, we are still traversing in order, but we need to nest all the _successive_ lambdas after the current element.
Here is an example. Suppose we have `ls='(1 2 3)`.

```racket
(λ(so-far-nothing) (hole-1 (append-dls so-far-nothing (* 2 1))))

```
What is `hole-1`?

```racket
hole-1 = (λ(so-far-1) (hole-2 (append-dls so-far-1 (* 2 2))))

```

This is because, if you substitute `hole-1` with its full expression, you get:

```racket
(λ(so-far-nothing) ((λ(so-far-1) (hole-2 (append-dls so-far-1 (* 2 2))))
                (append-dls so-far-nothing (* 2 1))))
= (λ(so-far-nothing) (hole-2 
                      (append-dls 
                        (append-dls so-far-nothing (* 2 1))
                        (* 2 2)))
)
```

Right, so what is `hole-2`? Why, the same thing as `hole-1`, except for `3`.

```racket
hole-2 = (λ(so-far-2) (hole-3 (append-dls so-far-2 (* 2 3))))

```

Substituting this back, we get:

```racket
(λ(so-far-nothing) ((λ(so-far-2) (hole-3 (append-dls so-far-2 (* 2 3))))
                      (append-dls 
                        (append-dls so-far-nothing (* 2 1))
                        (* 2 2)))
)
= (λ(so-far-nothing) (hole-3 (append-dls
                              (append-dls 
                                (append-dls so-far-nothing
                                  (* 2 1))
                                (* 2 2))
                              (* 2 3)))
)
```

Great, now, what is `hole-3`? Well, we want to terminate the recursive build here, because we reach the base case. Assume that `hole-3` is just the identity function. Give it `so-far-3`.

```racket
hole-3 = (λ(so-far-3) so-far-3)
```

Substituting this back into our expression, we get:

```racket
(λ(so-far-nothing) ((λ(so-far-3) so-far-3)
                            (append-dls
                              (append-dls 
                                (append-dls so-far-nothing
                                  (* 2 1))
                                (* 2 2))
                              (* 2 3)))
)
= (λ(so-far-nothing) 
  (append-dls
    (append-dls 
      (append-dls so-far-nothing
        (* 2 1))
      (* 2 2))
    (* 2 3))
)
```
If we run this structure with `so-far-nothing` as the empty difference list (which is just `(λ(t) t)`), we get:

```racket
(append-dls
  (append-dls 
    (append-dls (λ(t) t)
      (* 2 1))
    (* 2 2))
  (* 2 3))
= (append-dls
  (append-dls 
    (λ(t) (cons 2 t))
    (* 2 2))
  (* 2 3))
= (append-dls
    (λ(t) (cons 2 (cons 4 t)))
  (* 2 3))
= (λ(t) (cons 2 (cons 4 (cons 6 t))))
```
Coming back to the generalised pattern, the above structure that we just worked out by hand, can be built recursively, like so:

```racket
(define build
  (λ(ls f)
  ...
  hole = (build (cdr ls) f)
  (λ(so-far) (hole (append-dls so-far (* 2 (car ls))))) ;; (car ls) is the current element at the current recursion depth when building the continuation structure
  )
)
```
Fleshing this out to include the base case for the recursive build (where we add some minor additions to convert the difference list into a normal list, and then call `f`), we can rewrite the CPS style of `double-cc` with computation happening in the forward order:

```racket
(define append-dls
  (λ(dls a)
    (λ(tail) (dls (cons a tail)))
  )
)

(define double-forward-cc
  (λ(ls f)
    (cond
      ((null? ls) (λ(so-far) (f (so-far '()))))
      (else
        (let ((hole (double-forward-cc (cdr ls) f)
             ))
          (λ(so-far)
            (printf "Computing...~a\n" (car ls))
            (hole
              (append-dls so-far (* 2 (car ls)))
            )
          )
        )
      )
    )
  )
)
```

We can run this using:

```racket
((double-forward-cc '(1 2) (λ(x) x)) (λ(tail) tail))
```
The trace for the input of `'(1)` looks like the following, written using lambda calculus notation. Write $$D$$ for `double-forward-cc` with $$f$$ fixed, and $$I$$ for the identity $$\lambda x.x$$. Building the structure for `'(1)` gives one hole, which is the base case:

$$
\begin{aligned}
\text{hole}_1 = (D\ \texttt{'()}) &= \lambda s_0.\,(f\ (s_0\ \texttt{'()})) \\
(D\ \texttt{'(1)}) &= \lambda s_1.\,(\text{hole}_1\ \{\lambda t_1.\,(s_1\ (\texttt{cons}\ 2\ t_1))\})
\end{aligned}
$$

Here $$\{\lambda t_1.\,(s_1\ (\texttt{cons}\ 2\ t_1))\}$$ is what `(append-dls so-far (* 2 1))` evaluates to; the doubling has already happened by the time the difference list is built. Applying this to $$I$$, i.e., running `((double-forward-cc '(1) (λ(x) x)) (λ(t) t))`, gives us the following trace:

$$
\begin{aligned}
\quad &\big((D\ \texttt{'(1)})\ I\big) \\
&\big(\text{hole}_1\ \{\lambda t_1.\,(I\ (\texttt{cons}\ 2\ t_1))\}\big) && \text{prints "Computing...1"} \\
&\big(f\ [\{\lambda t_1.\,(I\ (\texttt{cons}\ 2\ t_1))\}\ \texttt{'()}]\big) \\
&\big(f\ (I\ (\texttt{cons}\ 2\ \texttt{'()}))\big) \\
&(f\ \texttt{'(2)}) \\
&\texttt{'(2)}
\end{aligned}
$$

For the input `'(1 2)`, there are now two holes to build before anything runs:

$$
\begin{aligned}
\text{hole}_2 = (D\ \texttt{'()}) &= \lambda s_0.\,(f\ (s_0\ \texttt{'()})) \\
\text{hole}_1 = (D\ \texttt{'(2)}) &= \lambda s_1.\,(\text{hole}_2\ \{\lambda t_2.\,(s_1\ (\texttt{cons}\ 4\ t_2))\}) \\
(D\ \texttt{'(1 2)}) &= \lambda s_2.\,(\text{hole}_1\ \{\lambda t_1.\,(s_2\ (\texttt{cons}\ 2\ t_1))\})
\end{aligned}
$$

Applying this to $$I$$ (the `(λ(tail) tail)`) gives us the following trace:

$$
\begin{aligned}
\quad &\big((D\ \texttt{'(1 2)})\ I\big) \\
&\big(\text{hole}_1\ \{\lambda t_1.\,(I\ (\texttt{cons}\ 2\ t_1))\}\big) && \text{prints "Computing...1"} \\
&\big(\text{hole}_2\ \{\lambda t_2.\,(\{\lambda t_1.\,(I\ (\texttt{cons}\ 2\ t_1))\}\ (\texttt{cons}\ 4\ t_2))\}\big) && \text{prints "Computing...2"} \\
&\big(f\ [\{\lambda t_2.\,(\{\lambda t_1.\,(I\ (\texttt{cons}\ 2\ t_1))\}\ (\texttt{cons}\ 4\ t_2))\}\ \texttt{'()}]\big) \\
&\big(f\ [\{\lambda t_1.\,(I\ (\texttt{cons}\ 2\ t_1))\}\ (\texttt{cons}\ 4\ \texttt{'()})]\big) \\
&\big(f\ [\{\lambda t_1.\,(I\ (\texttt{cons}\ 2\ t_1))\}\ \texttt{'(4)}]\big) \\
&\big(f\ (I\ (\texttt{cons}\ 2\ \texttt{'(4)}))\big) \\
&(f\ \texttt{'(2 4)}) \\
&\texttt{'(2 4)}
\end{aligned}
$$

The holes are entered from the outside in, so 1 is visited before 2; the combination allows the results (which are computed in forward order) to be appended in turn to the difference list. The base case materialises the difference list into a plain list and passes it to `f`.

## Forward and backward, side by side

Both `double-cc` and `double-forward-cc` have the same V shape: the left arm goes down into the recursion, and the right arm comes back up. The only design choice is which arm the work sits on. Here is `double-cc`, where all the work sits on the way back up, so the elements are doubled in reverse:

```
double-cc '(1 2 3) I

 going down: wrap boxes                        coming up: boxes fire
 (nothing computed yet)                        (read bottom to top)

  '(1 2 3)                                              '(2 4 6)
      ╲  wrap box for 1                     ×2, cons 2  ╱
     '(2 3)                                        '(4 6)
         ╲  wrap box for 2             ×2, cons 4  ╱
         '(3)                                  '(6)
             ╲  wrap box for 3    ×2, cons 6  ╱
              '() ────── (next '()) ─────────▶
```
{: .diagram}

And here is `double-forward-cc`, where the doubling has moved to the way down:

```
((double-forward-cc '(1 2 3) f) I)

 going down: holes fire                        coming up: list materialises
 (doubling happens here)                       (read bottom to top)

  hole for 1: visit 1, ×2 → 2                           '(2 4 6)
      ╲                                       cons 2  ╱
     hole for 2: visit 2, ×2 → 4                   '(4 6)
         ╲                               cons 4  ╱
         hole for 3: visit 3, ×2 → 6           '(6)
             ╲                       cons 6  ╱
              base: (so-far '()) ───────────▶
```
{: .diagram}

The `cons`es stay on the right arm in both, which is why both versions produce `'(2 4 6)`, even though one doubles 3, 2, 1 and the other doubles 1, 2, 3.

The two arms of the V are really two separate sets of boxes within boxes, and the rule from earlier, that execution always proceeds from the outermost box first, applies to each set. Using the notation of the derivation above, with `I` standing for `so-far-nothing` (the empty difference list `(λ(t) t)`), the first set is the holes. The hole for 1 is the outermost, so the holes run forward. Note that what each hole passes on is a difference list, i.e., a function still waiting for its tail, not a plain list; nothing becomes an actual list until the base case supplies `'()`:

```
              I
              │
╭─────────────▼── hole for 1 ───────────────────────────────────────────╮
│             so-far = I                                                │
│             visit 1: 2 × 1 = 2                                        │
│             │ next hole gets (append-dls I 2)                         │
│             │                                                         │
│  ╭──────────▼── hole for 2 ────────────────────────────────────────╮  │
│  │          so-far = (append-dls I 2)                              │  │
│  │          visit 2: 2 × 2 = 4                                     │  │
│  │          │ next hole gets                                       │  │
│  │          │ (append-dls (append-dls I 2) 4)                      │  │
│  │          │                                                      │  │
│  │  ╭───────▼── hole for 3 ─────────────────────────────────────╮  │  │
│  │  │       so-far = (append-dls (append-dls I 2) 4)            │  │  │
│  │  │       visit 3: 2 × 3 = 6                                  │  │  │
│  │  │       │ base gets                                         │  │  │
│  │  │       │ (append-dls (append-dls (append-dls I 2) 4) 6)    │  │  │
│  │  │       │                                                   │  │  │
│  │  │  ╭────▼── base ────────────────────────────────────────╮  │  │  │
│  │  │  │    so-far =                                         │  │  │  │
│  │  │  │    (append-dls (append-dls (append-dls I 2) 4) 6)   │  │  │  │
│  │  │  │    still a λ, not a list:                           │  │  │  │
│  │  │  │    (f (so-far '()))                                 │  │  │  │
│  │  │  ╰─────────────────────────────────────────────────────╯  │  │  │
│  │  ╰───────────────────────────────────────────────────────────╯  │  │
│  ╰─────────────────────────────────────────────────────────────────╯  │
╰───────────────────────────────────────────────────────────────────────╯
              │
              ▼
              '(2 4 6), passed to f
```
{: .diagram}

The base case triggers the second set: the cells of the difference list. Each `append-dls` wraps the difference list so far in a new cell, so the cell for the *last* element is the outermost, and the cells run backward:

```
              '()
              │
╭─────────────▼── cell for 6 ───────────────────────────────────────────╮
│             (append-dls (append-dls (append-dls I 2) 4) 6)            │
│             cons 6 '() = '(6)                                         │
│             │ (append-dls (append-dls I 2) 4) gets '(6)               │
│             │                                                         │
│  ╭──────────▼── cell for 4 ────────────────────────────────────────╮  │
│  │          (append-dls (append-dls I 2) 4)                        │  │
│  │          cons 4 '(6) = '(4 6)                                   │  │
│  │          │ (append-dls I 2) gets '(4 6)                         │  │
│  │          │                                                      │  │
│  │  ╭───────▼── cell for 2 ─────────────────────────────────────╮  │  │
│  │  │       (append-dls I 2)                                    │  │  │
│  │  │       cons 2 '(4 6) = '(2 4 6)                            │  │  │
│  │  │       │ I gets '(2 4 6)                                   │  │  │
│  │  │       │                                                   │  │  │
│  │  │  ╭────▼── I · identity ────────────────────────────────╮  │  │  │
│  │  │  │    returns '(2 4 6)                                 │  │  │  │
│  │  │  ╰─────────────────────────────────────────────────────╯  │  │  │
│  │  ╰───────────────────────────────────────────────────────────╯  │  │
│  ╰─────────────────────────────────────────────────────────────────╯  │
╰───────────────────────────────────────────────────────────────────────╯
              │
              ▼
              '(2 4 6)
```
{: .diagram}

# Why Continuations?

Having built all of this up, it is fair to ask what we gain from writing code inside out. Here is what I find compelling about it.

**Every call is a tail call.** Look at `sum-n-cc` again: the recursive call is the very last thing each invocation does, and nothing waits for it to return. The ordinary `sum-n` has to remember "add `n` to whatever comes back" on the stack for every level of recursion. `sum-n-cc` still has to remember that work, but it remembers it in the chain of boxes, which lives on the heap, instead of on the stack. The pending work has not gone away; it has become a value we can see and hold.

**Control flow becomes a value.** Once "what happens next" is just an argument, a function can decide what to do with it: call it, call it more than once, store it for later, or not call it at all. Here is a product of a list which stops as soon as it sees a 0:

```racket
(define product-cc
    (λ(ls next)
        (cond
            ((null? ls) (next 1))
            ((zero? (car ls)) 0)
            (else
                (product-cc (cdr ls)
                    (λ(rest-product)
                        (next (* (car ls) rest-product))
                    )
                )
            )
        )
    )
)
```

The `zero?` clause simply never calls `next`. None of the multiplications waiting in the boxes ever run; `(product-cc '(5 0 7 8) (λ(x) x))` gives 0 without performing a single multiplication. This is deliberately breaking our own rule of not using return values, and that is the point: since every call is a tail call, a plain return goes straight back to the original caller, abandoning the whole chain of boxes. Early exits, exceptions, generators and coroutines can all be built out of this idea of choosing which continuation to run. Python's `yield` is a limited form of this: it pauses the function, and the rest of the function becomes a continuation which you resume, fittingly, by calling `next()` on the generator.

**Evaluation order is spelled out.** As we saw with `double-nested-cc`, CPS forces you to decide what runs first, because each step has to be written inside the continuation of the one before it. Nothing is left to the language's evaluation order.

**Computations can be built now and run later.** The chain `(add-1-cc (add-2-cc (add-3-cc (λ(x) x))))` is a complete computation, wired up and waiting for its starting value. Building a computation separately from running it is a recurring idea, from callbacks in asynchronous code (which are continuations by another name) to compilers which convert programs into CPS so that every jump in control flow is explicit.

Racket keeps track of a continuation for every expression, even in code that never mentions one. `call/cc` (short for *call with current continuation*) hands you that hidden continuation as a function, and the boxes-within-boxes picture is a good one to have in mind when meeting it.

