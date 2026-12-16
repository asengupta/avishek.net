---
title: "Yet another Monad tutorial"
author: avishek
usemathjax: true
mermaid: false
tags: ["Monads", "Applicatives", "Functional Programming", "Racket", "Lisp", "Haskell"]
draft: false
---

_Well, here goes nothing. We will be using Racket / Scheme for these examples._

For our work, we will not be using any type system, preferring to work with `cons`, `car`, and `cdr`. There are a few caveats to this article. I will not lay out all the "laws" explicitly; I will mention them in passing if they fall out of the current narrative. The reason is that I want the intuition to emerge from applying these design patterns, and learning the laws themselves leads to a very mechanical interpretation which is not useful, and doesn't help retention of the idea.
I have internalised a couple of "mnemonics" that help me understand and retain the unifying ideas without drowning in multiple concepts. I lay those out unapologetically, in the hopes that those help with transferring the intuition that I feel is the point of this article; where applicable, I have inserted asides to note where these mnemonics do not exactly apply.

Aside on setup: We will only be using very basic Lisp for this, and will not bother about strong typing (which is of course an important and useful aspect of the whole thing, but I prefer to communicate the intuition, rather than the formal verbiage to start with).

Racket provides all the functions that we will use, with the exception of `atom?`, which we can define as below:

```racket
(define atom? (λ(x) (and (not (pair? x)) (not (null? x)))))
```

# Boxes

The term "box" is a good starting point, though as we shall see, it can be a somewhat loose metaphor when we look at a more advanced monad construction like the State monad, but for our purposes, calling it a box will suffice. At some point, we will redefine what it means to be a box. Intuitively, the box mentally represents a static data structure, like a tuple, list, etc., but that will not always be the case; for now, the intuitive meaning will suffice.
These boxes all share a common characteristic: they don't really care about the type of values stored in them. Consider a strongly-typed list; it can be a list of numbers, strings, or functions. It has properties that are not dependent upon the type of the values stored inside it, like length. Here are examples of some boxes.

- **Lists**: We just talked about this; it contains (possibly) multiple values of the same type.
- **Maybe**: This box is used for representing concrete values, or the absence of any value. In Scheme, we can define this simply as:

```racket
(define just (λ(x) (cons 'just x)))
(define nothing 'nothing)
```

Conceptually, this is a box which either holds a concrete value or `nothing`. We can always check if it holds a concrete value or not using `(if (not (atom? m)) ...)`

- **Either**: A tuple that either contains a non-error result, or an error value. You can write it as:

```racket
(define result (λ(r) (cons 'result r)))
(define error (λ(err) (cons 'error err)))
```

Note that we override Racket's built-in `error` for this, but it should not be a problem for this exercise.
Conceptually, this is a box which either holds a result or an error value. We can always check if it's a valid result or an error with `(if (eq? (car m) 'result))` and  `(if (eq? (car m) 'error) ...)`.

We will ignore terminology, and start with a simple premise: we wish to execute functions in a fixed straightline sequence. Consider a simple function `area`, which takes in three arguments, an operator and two numbers, and applies the operator to the numbers (in this case, we will use `multiply` for our `operator`).

```racket
(define multiply (curry *))
(define area
    (λ(operator)
        (λ(length)
            (λ(breadth)
                (operator length breadth)
            )
        )
    )
)
```
We would call it like `(((area multiply) 2) 3)`.
Note the signature of the function:

```haskell
area::(a -> a -> a) -> a -> a -> a
```

We'd like to write `area-measure` to only return areas for non-negative numbers, while also explicitly specifying `multiply` as the operator. We will first define the helper `measurement` to make sure that only non-negative values get through. Negative values yield `nothing`.

```racket
(define measurement
    (λ(l)
        (if (< l 0) nothing (just l))
    )
)
```

Now we can attempt to write an initial version of `area-measure`. This has checks at every stage to make sure that the argument just passed in is not `nothing`.

```racket
(define area-measure
    (λ(operator-box)
        (if (atom? operator-box) nothing
            (λ(l-measure)
                (if (atom? l-measure) nothing
                    (λ(b-measure)
                        (if (atom? b-measure) nothing
                            (just (((cdr operator-box) (cdr l-measure)) (cdr b-measure)))
                        )
                    )
                )
            )
        )
    )
)
```

Note the signature of the above function, it is the same as the original signature, except that everything is wrapped in `Maybe`.

```haskell
area-measure::Maybe (a -> a -> a) -> Maybe a -> Maybe a -> Maybe a
```

Even in this verbose version, there is a problem. Calling `(((area-measure (just multiply)) (measurement 5)) (measurement 10))` works, but returning `nothing` at any stage, causes computation to attempt to continue to treat `nothing` as a function, which, of course, causes program failure. Thus, something like `(((area-measure (just multiply)) (measurement (- 5))) (measurement 10))` results in failure.

But writing this out is extremely bothersome. Let's write a helper function, called `apply` (note that Racket has a built-in `apply`, so we are overriding it, but that should not be a problem for the purposes of this exercise):

```racket
(define apply
    (λ(f measure)
        (if (or (atom? f) (atom? measure)) nothing (just ((cdr f) (cdr measure))))
    )
)
```

We can write the entire computation, like so:

```racket
(apply (apply (just multiply) (measurement 2)) (measurement 3))
```

One thing to note: we check both `f` and `measure` for `nothing`, so as not to trigger the failure we mentioned in the verbose version.

Note the similarity of the pattern above to the plain multiplication, where `apply` is replaced with plain function application, and the operator and values are not in any box:

```racket
((multiply 2) 3)
```

If we wanted to calculate volumes, i.e., multiplying three numbers, we could write:

```racket
(apply (apply (just multiply) (apply (apply (just multiply) (measurement 2)) (measurement 3))) (measurement 4))
;; Similar to ((multiply ((multiply 2) 3)) 4)
```
Note, in the above snippet, that we had to apply `multiply` twice, because it is a binary operator; we will shortly discuss what happens with functions of other arities.

So, `area-measure` becomes:

```racket
(define area-measure
    (λ(operator-box)
        (λ(length-measure)
            (λ(breadth-measure)
                (apply (apply operator-box length-measure) breadth-measure)
            )
        )
    )
)
```
Notice how similar `area-measure` is to `area`, with the boxed versions assuming their usual positions, and `apply` standing in for plain function application; `apply` performs all the plumbing: the unboxing, the actual application, and then the re-boxing.

Let's extend this example to allow a `multiply3` which takes in three arguments to perform its computation (a somewhat contrived example):

```racket
(define multiply3
    (λ(a)
        (λ(b)
            (λ(c) ((multiply ((multiply a) b)) c))
        )
    )
)
```

Maybe we want to calculate volume, so we can write `volume-measure`. Let's also write the simple `volume` function for comparison:

```racket
(define volume-measure
    (λ(operator-box)
        (λ(length-measure)
            (λ(breadth-measure)
                (λ(height-measure)
                    (apply (apply (apply operator-box length-measure) breadth-measure) height-measure)
                )
            )
        )
    )
)

(define volume
    (λ(operator)
        (λ(length)
            (λ(breadth)
                (λ(height)
                    (((operator length) breadth) height)
                )
            )
        )
    )
)
```
We can call them like so:

```racket
((((volume-measure (just multiply3)) (measurement 2)) (measurement 3)) (measurement 4))
((((volume multiply3)  2) 3) 4)
```

Notice the similarities. An extra argument to a function results in another extra `apply`.

Let's go in the opposite direction; look at a function with a single argument. We pick a function which doubles a number.

```racket
(define double (λ(n) (* 2 n)))
```

As usual we write `double-measure` and plain `double-length`:

```racket
(define double-measure
    (λ(n-measure)
        (apply (just double) n-measure)
    )
)

(define double-length
    (λ(n) (double n))
)
```

## Applicatives and Functors, in one go

The Maybe construction we have built (we haven't explicitly declared it as a type, but the idea is the thing) is an **Applicative** type. Using `apply`, we can combine two different Maybe constructions into a single object; but the method of combination is not aware of the Maybe construction, i.e., `multiply`, `multiply3` continue to operate on the basic numbers themselves; `apply` abstracts away all the behind-the-scenes unwrapping and wrapping, so that when we use the wrapped types, the code looks very similar to the original unwrapped version, together with all the benefits of function composition through `apply`. In Haskell, `apply` looks like `<*>` and looks visually more aesthetic.

The other thing I've shown you already is a **Functor**. **Maybe** is also a functor, and it is the special case of the applicative where the arity of the mapping function is one. Take `double` and a `Maybe`, say `(just 5)`. Write a function `fmap` like so:

```racket
(define fmap
    (λ(mapping)
        (λ(n-measure)
            (if (atom? n-measure)
                nothing
                (just (mapping (cdr n-measure)))
            )
        )
    )
)
```

We can call it like so:

```racket
((fmap double) (measurement 45)) ;; (just . 90)
(apply (just double) (measurement 45)) ;; (just . 90)
```
This implies that:

```racket
((fmap f) m) = (apply (just f) m)
```

More generally, let's call the boxing operation `unit` in general, then the above rule becomes:

```racket
((fmap f) m) = (apply (unit f) m)
```

```haskell
fmap f m = unit f <*> m
```

It is important to note that a functor and an applicative are labels applied to types. The same type can be both a functor and an applicative. More usefully:

- If a type is an Applicative, it is also a valid Functor, and the Functor use case is the single argument mapping case of the Applicative type.
- If a type is a Functor, it is not necessarily an Applicative type; they can be a weaker version of Applicatives called (very creatively) **Semiapplicative**. Applicative types have an important extra requirement that we will discuss, but that shouldn't distract us from the core idea of applicative-like types.

It is important to note that a box can contain anything, a completely unfulfilled function, a partially curried function, a concrete value, whatever. An applicative simply combines two boxes in some logical way: it is up to the writer to orchestrate the correct order of applying functions and values.

## Short Circuiting Control Flow

So far, we have considered linear straightline application of functions. Let's look at a motivating example.

```haskell
apply::f (a -> b) -> f a -> f b
bind::f a -> (a -> f b) -> f b
```
```racket
(define nothing-if-negative
  (λ(n)
    (if (< n 0) nothing (just n))
  )
)

(define console-maybe
  (λ(n)
    (printf "Got ~a\n" n)
    (just n)
  )
)

(define bindm
  (λ(maybe whats-next)
    (if (atom? maybe) nothing (whats-next (cdr maybe)))
  )
)

```

## Detours through some mental models

**Monads are just applicatives whose mapping functions return wrapped values directly**; `bind` doesn't wrap the result itself.
This is somewhat correct, except that the canonical form of monadic composition does not take in a boxed function; it takes the raw function itself. You can still use a boxed function, though, and there are two ways to write the monad, depending upon how much of the internal plumbing you wish to expose.

Take the following example of adding two boxed numbers:

```racket
(define maybe-bind              ; boxed function, boxed argument, no rewrap
  (λ(boxed-fn)
    (λ(boxed-arg)
      (if (or (atom? boxed-fn) (atom? boxed-arg))
          nothing
          ((cdr boxed-fn) (cdr boxed-arg))))))

(define maybe-add-1               ; every stage boxed, so every step has the same shape
  (just (λ(x) (just (λ(y) (just (+ x y)))))))

((maybe-bind ((maybe-bind maybe-add-1) (just 3))) (just 4))   ; '(just . 7)
```

Here `maybe-bind` is laid bare; the `maybe-add-1` function starts out as a box, and every time a `maybe-bind` is fulfilled, a new boxed function (partially applied) is returned. Ignoring all the type-related atrocities, this exhibits all the strength of a monad.
Another way to express the same idea is to write a wrapper which abstracts away the plumbing, like so:

```racket
(define bindm
  (λ(m f)
    (if (atom? m) nothing (f (cdr m)))))

(define maybe-add-2
  (λ(mx my)
    (bindm mx 
      (λ(x)
        (bindm my
          (λ(y)
            (just (+ x y))
          )
        )
      )
    )
  )
)

(maybe-add-2 (just 3) (just 4))   ; '(just . 7)
```

The first one is more composable if you use `maybe-bind` to compose everything, since you can bind partially curried versions of `maybe-add-1` (everything returns a box, whether it contains a function or a concrete value). The convention in Haskell, however, is the second version. Both versions are useful examples (I hope) of different ways of expressing the same monad.

Note that the type signatures of the two `bind` functions are almost exactly the same, save the argument ordering, and the boxed/unboxed function.

```haskell
maybeBind::f (a -> f b) -> f a -> f b
bindm::f a -> (a -> f b) -> f b
```

The first one is also the closest to an applicative in shape; the idea being that you put whatever you want in the boxes; as long as the left side is a box with a curried function which always returns a box, you should be fine. The order of currying of `maybe-bind` is just to demonstrate its closeness to the applicative style; you can reverse it without any issues.

The second form is more restrictive in terms of what is on the left and right side, but is syntactically cleaner, since you don't need to box functions. It is also the standard way of doing monads in Haskell. Again, the order of `bindm` is a syntactic decision in Haskell, not fundamental.

## Notes

- Ordering of `>>=` and `<*>`, and their inverted `=<<` and `<**>` counterparts
- Making the next step run / not run depending upon the result of the previous step: Monads
- Maybe monad
- State Monad
    - Extending the Applicative pattern: The boxed balance operator and the infinite pac-man function
    - The standard formulation
        - What is the box here? (It's the function, but it's not wrapping a value in the conventional sense)
        - What is the value being "encapsulated"? (HINT: It's the output of the state transformer)
        - Both sides run state transformers
        - Aside: how is it different from Maybe arithmetic operator application? (HINT: operators combine LHS and RHS, so depending upon which operator (), here LHS + RHS run their own operations, with LHS feeding into RHS)
        - Right hand side state transformer is dynamically determined
