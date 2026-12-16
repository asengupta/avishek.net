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
I have internalised a couple of "mnemonics" that help me understand and retain the unifying ideas without drowning in multiple concepts. I lay those out unapogetically, in the hopes that those help with transferring the intuition that I feel is the point of this article; where applicable, I have inserted asides to note where these mnemonics do not exactly apply.

# Boxes

The term "box" is a good starting point, though as we shall see, it can be a somewhat loose metaphor when we look at a more advanced monad construction like the State monad, but for our purposes, calling it a box will suffice. At some point, we will redefine what it means to be a box. Intuitively, the box mentally represents a static data structure, like a tuple, list, etc., but that will not always be the case; for now, the intuitive meaning will suffice.
These boxes all share a common characteristic: they don't really care about the type of values stored in them. Consider a strongly-typed list; it can be a list of numbers, strings, or functions. It has properties that are not dependent upon the type of the values stored inside it, like length. Here are examples of some boxes.

- **Lists**: We just talked about this; it contains (possibly) multiple values of the same type.
- **Maybe**: This box is used for representing concrete values, or the absence of any value. In Scheme, we can define this simply as:

```racket
(define just (λ(x) (cons 'just x)))
(define nothing 'nothing)
```

Conceptually, this is a box which either holds a concrete value or `Nothing`. We can always check if it holds a concrete value or not using `(if (not (atom?) m) ...)`

- **Either**: A tuple that either contains a non-error result, or an error value. You can write it as:

```racket
(define result (λ(r) (cons 'result r)))
(define error (λ(err) (cons 'error err)))
```

Conceptually, this is a box which either holds a result or an error value. We can always check if it's a valid result or an error with `(if (eq? (car m) 'result))` and  `(if (eq? (car m) 'error) ...)`.

We will ignore terminology, and start with a simple premise: we wish to execute functions in a fixed straightline sequence. Consider a simple function `area`, which takes in three arguments and multiplies them.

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
Note the function of the signature:

```racket
area::(a -> a -> a) -> a -> a -> a
```

We'd like to write `area-measure` to only return volumes for positive numbers, while also explicitly specifying `multiply` as the operator. That is, we want to call:

```racket
(define measurement
    (λ(l)
        (if (< l 0) nothing (just l))
    )
)

(define nothing `nothing)
(define just (λ(x) (cons 'just x)))
```


The above could be written as:

```racket
(define area-measure
    (λ(operator-box)
        (if (atom? operator-box) nothing
            (λ(l-measure)
                (if (atom? l-measure) nothing
                    (λ(b-measure)
                        (if (atom? b-measure) nothing
                            ((cdr measurement) (operator (cdr l-measure) (cdr b-measure)))
                        )
                    )
                )
            )
        )
    )
)
```

Note the signature of the above function, it is the same as the original signature, except that everything is wrapped in `Just`.

```racket
area::Just (a -> a -> a) -> Just a -> Just a -> Just a
```
But writing this out extremely bothersome. Let's write a helper function, called `apply`:

```racket
(define apply
    (λ(f measure)
        (if (atom? measure) nothing (just ((cdr f) (cdr measure))))
    )
)
```

We can write the entire computation, like so:

```racket
(apply (apply (just multiply (measurement 2)) (measurement 3))
```
Note the similarity of the pattern above to the plain mulitplication, where `apply` is replaced with plain function application, and the operator and values are not in any box:

```racket
((multiply 2) 3)
```

If we wanted to calculated volumes, i.e., multiplying three numbers, wecould write:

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
```

## Applicatives and Functors, in one go

The Maybe construction we have built (we haven't explcitly declared it as a type, but the idea is the thing) is an **Applicative** type. Using `apply`, we can combine two different Maybe constructions into a single object; but the method of combination is not aware of the Maybe construction, i.e., `multiply`, `multiply3` continue to operate on the basic numbers themselves; `apply` abstracts away all the behind-the-scenes unwrapping and wrapping, so that when we use the wrapped types, the code looks very similar to the original unwrapped version, together with all the benefits of function composition through `apply`. In Haskell, `apply` looks like `<*>` and looks visually more aesthetic.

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
((fmap f) m) = ((apply (Maybe f) m)
```

More generally, let's call the boxing operation `unit` in general, then the above rule becomes:

```racket
((fmap f) m) = ((apply (unit f) m)
```

```haskell
fmap f m = unit f <*> m
```

It is important to note that a functor and an applicative are labels applied to types. The same type can be both a functor and an applicative. More usefully:

- If a type is an Applicative, it is also a valid Functor, and the Functor use case is the single argument mapping case of the Applicative type.
- If a type is a Functor, it is not necessarily an Applicative type.

What we have done is convert our original signature.
There are three use cases we will address:


- Simple mappings on individual boxes: Functors
- Combining boxes: Applicatives
- When the mapping needs to emit boxes: Monads
- Maybe monad
    - Using bind as the primary composition operator
        - Specificity and drawbacks (have to wrap every curried function, stuck with one wrapped type, so have to keep rewriting for new monadic types)
    - The standard formulation, and the importance of interface functions (bind and unit)
- State Monad
    - Extending the Applicative pattern: The boxed balance operator and the infinite pac-man function
    - The standard formulation
        - What is the box here? (It's the function, but it's not wrapping a value in the conventional sense)
        - What is the value being "encapsulated"? (HINT: It's the output of the state transformer)
        - Both sides run state transformers
        - Aside: how is it different from Maybe arithmetic operator application? (HINT: operators combine LHS and RHS, here LHS + RHS run their own operations, with LHS feeding into RHS)
        - Right hand side state transformer is dynamically determined
