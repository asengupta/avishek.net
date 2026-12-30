---
title: "Yet another Monad tutorial: Part One"
author: avishek
usemathjax: true
mermaid: false
tags: ["Monads", "Applicatives", "Functional Programming", "Racket", "Lisp", "Haskell"]
draft: false
---

_In this post, we will introduce the core ideas surrounding monads, building up from functors and applicatives. We will set up a useful (if imprecise) mental model to think about them without getting lost in the details. Instead of following canonical constructions of these ideas, we will attempt to build up intuition through elementary Lisp syntax, while deferring the static type enforcement aspects that you'd normally work with in, say, Haskell._

- [Part One: Functors, Applicatives, and Monads in Lisp (this one)]({% post_url 2026-12-15-yet-another-monad-tutorial-part-1 %})
- [Part Two: State Transformers]({% post_url 2026-12-19-yet-another-monad-tutorial-part-2 %})
- [Part Three: Recursion, Laws, and Kleisli Composition]({% post_url 2026-12-19-yet-another-monad-tutorial-part-3 %})

* TOC
{:toc}

There are some caveats to be aware of before diving into the post:

- I have **mixed Lisp and Haskell** freely in this post, though I have restricted Haskell syntax to (mostly) expressing type signatures. All the code is in Lisp / Scheme / Racket.
- For our work, **we will not be using static typing for example code**, preferring to work with `cons`, `car`, `cdr`, `let`, `let*`, etc. Of course, using a type system drastically reduces the kinds of errors that can occur, but I found Lisp surprisingly enjoyable because it let me express the ideas I wanted to communicate without burdening me upfront with type restrictions.
- Most monad tutorials I've read arrive at the monad laws at one point or another. **I will not lay out all the laws explicitly** (not in Part One at least); I may mention them in passing if they fall out of the current narrative. The reason is that I want the intuition to emerge from applying these design patterns, and learning the laws themselves leads to a very mechanical interpretation which is not useful, and doesn't help retention of the idea.
- I have included a couple of **mental models that help me understand and retain the unifying ideas** without drowning in multiple concepts. I lay those out unapologetically, in the hopes that those help with transferring the intuition that I feel is the point of this article; where applicable, I have inserted asides to note where these mnemonics do not exactly apply.

Racket provides all the functions that we will use, with the exception of `atom?`, which we can define as below:

```racket
(define atom? (λ(x) (and (not (pair? x)) (not (null? x)))))
```

## Boxes

The term "box" is a good starting point, though as we shall see, it can be a somewhat loose metaphor when we look at a more advanced monad construction like the State monad, but for our purposes, calling it a box will suffice. At some point, we will extend the definition of what it means to be a box. Intuitively, the box mentally represents a static data structure, like a tuple, list, etc., but that will not always be the case; for now, the intuitive meaning will suffice.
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
Conceptually, this is a box which either holds a result or an error value. We can always check if it's a valid result or an error with `(if (eq? (car m) 'result) ...)` and `(if (eq? (car m) 'error) ...)`.

```text
 A box is a tag plus whatever it holds:

   ┌──────┬─────┐            ┌─────────┐
   │ just │  5  │            │ nothing │    ◄─ Maybe: a value,
   └──────┴─────┘            └─────────┘       or no value at all
    (just . 5)                'nothing

   ┌────────┬─────┐          ┌───────┬─────────────┐
   │ result │ 42  │          │ error │ "bad input" │   ◄─ Either
   └────────┴─────┘          └───────┴─────────────┘
    (result . 42)             (error . "bad input")

 The tag says which kind of box it is. The payload can be
 anything: a number, a string, a function.
```
{: .diagram}

There are a couple of terms that you will hear frequently in relation to applicatives (and monads): **pure** and **return**. They both mean the same thing (`return` in this context is different from the `return` we use in mainstream programming languages); they represent the interface function that takes a core computational type and stuffs it into a box. So, when you write `(just 5)` for the `Maybe` type, `just` is the _pure_ interface function for the `Maybe` type, i.e. `pure = just`. We will use `pure` in the rest of this post.

## Operations on Boxes

We will ignore terminology, and start with a simple premise: **we wish to execute functions in a fixed straightline sequence**. Consider a simple function `area`, which takes in three arguments, an operator and two numbers, and applies the operator to the numbers (in this case, we will use `multiply` for our `operator`).

```racket
(define multiply (curry *))
(define area
    (λ(operator)
        (λ(length)
            (λ(breadth)
                (operator length breadth)))))
```
We would call it like `(((area multiply) 2) 3)`.
Note the signature of the function:

```haskell
area::(a -> a -> a) -> a -> a -> a
```

**We'd like to write `area-measure` to only return areas for non-negative numbers**, while also explicitly specifying `multiply` as the operator. We will first define the helper `measurement` to make sure that only non-negative values get through. Negative values yield `nothing`.

```racket
(define measurement
    (λ(l)
        (if (< l 0) nothing (just l))))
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
                            (just (((cdr operator-box) (cdr l-measure)) (cdr b-measure))))))))))
```

Note the signature of the above function, it is the same as the original signature, except that everything is wrapped in `Maybe`.

```haskell
area-measure::Maybe (a -> a -> a) -> Maybe a -> Maybe a -> Maybe a
```

Even in this verbose version, there is a problem. Calling `(((area-measure (just multiply)) (measurement 5)) (measurement 10))` works, but returning `nothing` at any stage causes computation to attempt to continue to treat `nothing` as a function, which, of course, causes program failure. Thus, something like `(((area-measure (just multiply)) (measurement (- 5))) (measurement 10))` results in failure.

But writing this out is extremely bothersome. Let's write a helper function, called `apply` (note that Racket has a built-in `apply`, so we are overriding it, but that should not be a problem for the purposes of this exercise):

```racket
(define apply
    (λ(f measure)
        (if (or (atom? f) (atom? measure)) nothing (just ((cdr f) (cdr measure))))))
```

We can write the entire computation, like so:

```racket
(apply (apply (just multiply) (measurement 2)) (measurement 3))
```

One thing to note: we check both `f` and `measure` for `nothing`, so as not to trigger the failure we mentioned in the verbose version.

```text
 One apply step: (apply (just multiply) (just 2))

   (just . multiply) ──unwrap──► multiply ──┐
                                            ├──► (multiply 2)
   (just . 2) ───────unwrap──► 2 ───────────┘         │
                                                     wrap
                                                      ▼
                                          (just . (multiply 2))

 If either side is 'nothing, apply skips all of that:

   'nothing    + anything   ──►  'nothing
   anything    + 'nothing   ──►  'nothing

 The whole computation is two apply steps, one per argument:

   (just multiply)    (measurement 2)
          │                 │
          └───── apply ─────┘
                   │
          (just (multiply 2))    (measurement 3)
                   │                   │
                   └────── apply ──────┘
                             │
                         (just . 6)
```
{: .diagram}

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
                (apply (apply operator-box length-measure) breadth-measure)))))
```

Notice how similar `area-measure` is to `area`, with the boxed versions assuming their usual positions, and `apply` standing in for plain function application; `apply` performs all the plumbing: the unboxing, the actual application, and then the re-boxing.

Let's extend this example to allow a `multiply3` which takes in three arguments to perform its computation (a somewhat contrived example):

```racket
(define multiply3
    (λ(a)
        (λ(b)
            (λ(c) ((multiply ((multiply a) b)) c)))))
```

Maybe we want to calculate volume, so we can write `volume-measure`. Let's also write the simple `volume` function for comparison:

```racket
(define volume-measure
    (λ(operator-box)
        (λ(length-measure)
            (λ(breadth-measure)
                (λ(height-measure)
                    (apply (apply (apply operator-box length-measure) breadth-measure) height-measure))))))

(define volume
    (λ(operator)
        (λ(length)
            (λ(breadth)
                (λ(height)
                    (((operator length) breadth) height))))))
```
We can call them like so:

```racket
((((volume-measure (just multiply3)) (measurement 2)) (measurement 3)) (measurement 4))
((((volume multiply3)  2) 3) 4)
```

Notice the similarities. An extra argument to a function results in another extra `apply`.

```text
   Plain application              Boxed application
   ─────────────────              ─────────────────
   multiply3                      (just multiply3)
       │   2                          │   apply (measurement 2)
       ▼                              ▼
   (multiply3 2)                  (just (multiply3 2))
       │   3                          │   apply (measurement 3)
       ▼                              ▼
   ((multiply3 2) 3)              (just ((multiply3 2) 3))
       │   4                          │   apply (measurement 4)
       ▼                              ▼
       24                         (just . 24)

   one argument,                  one argument,
   one application                one apply
```
{: .diagram}

Let's go in the opposite direction; look at a function with a single argument. We pick a function which doubles a number.

```racket
(define double (λ(n) (* 2 n)))
```

As usual we write `double-measure` and plain `double-length`:

```racket
(define double-measure
    (λ(n-measure)
        (apply (just double) n-measure)))

(define double-length
    (λ(n) (double n)))
```

## Applicatives and Functors, in one go

The Maybe construction we have built (we haven't explicitly declared it as a type, but the idea is the thing) is an **Applicative** type. Using `apply`, we can combine two different Maybe constructions into a single object; but the method of combination is not aware of the Maybe construction, i.e., `multiply`, `multiply3` continue to operate on the basic numbers themselves; `apply` abstracts away all the behind-the-scenes unwrapping and wrapping, so that when we use the wrapped types, the code looks very similar to the original unwrapped version, together with all the benefits of function composition through `apply`. In Haskell, `apply` looks like `<*>` and looks visually more aesthetic.

The other thing I've shown you already is a **Functor**. **Maybe** is also a functor, and it is the special case of the applicative where the arity of the mapping function is one. Take `double` and a `Maybe`, say `(just 45)`. Write a function `fmap` like so:

```racket
(define fmap
    (λ(mapping)
        (λ(n-measure)
            (if (atom? n-measure)
                nothing
                (just (mapping (cdr n-measure)))))))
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

More generally, let's call the boxing operation `pure` in general, then the above rule becomes:

```racket
((fmap f) m) = (apply (pure f) m)
```

```haskell
fmap f m = pure f <*> m
```

```text
 fmap and apply do the same plumbing; they differ only in
 whether the function arrives in a box.

   fmap:    double       +  (just . 45)  ──►  (just . 90)
   apply:  (just double) +  (just . 45)  ──►  (just . 90)

   Inside both:

     (just . 45) ──unwrap──► 45 ──double──► 90 ──wrap──► (just . 90)
```
{: .diagram}

It is important to note that a functor and an applicative are labels applied to types. The same type can be both a functor and an applicative. More usefully:

- **If a type is an Applicative, it is also a valid Functor**, and the **Functor use case is the single argument mapping case of the Applicative type**.
- **If a type is a Functor, it is not necessarily an Applicative type**.
- Applicatives require a `pure` function to exist. There can be applicative-like types without `pure` called (very creatively) **Semiapplicative**. We will discuss semiapplicatives in a follow-up post, and why they are also a useful variation in their own right, but that shouldn't distract us from the core idea of applicative-like types.

It is important to note that a box can contain anything, a completely unfulfilled function, a partially curried function, a concrete value, whatever. An applicative simply combines two boxes in some logical way: it is up to the writer to orchestrate the correct order of applying functions and values.

<div class="callout large" markdown="1">

### Characteristics of Applicatives
- Applicatives allow for **n-ary function application on boxes**. The vanilla analog is function application.
- Applicatives are for creating versions of **n-ary functions which can take boxed versions of their original arguments**.
- The arguments in an applicative chain have already been determined; thus `apply` can inspect the box structure of both sides before combining them (this is different from looking at the wrapped inner structure). Therefore, they look like function application: compare `(f a b c)` with `(Just f) <*> a <*> b <*> c` (in Haskell syntax).
- Applicative `apply` only knows about the structure of the box; it is not allowed to know anything about the inner computational type, including what the actual computational type is.
- Applicative types must have a sensible `pure` interface function.

</div>

## Aside: Monoids

In the mathematical sense, an applicative requires combination of the LHS and RHS (in `apply`) to be function application. However, nothing prevents us from redefining `apply` to combine them in a different way.
In that case, when all the types are same, i.e., `<*>::f a -> f a -> f a`, it's no longer an Applicative, but a **Monoid**. The distinction isn't worth worrying about for now.

## Monads: Deciding which box to return

So far, we have considered linear straightline application of functions. Here's the multiplication calculation done through `apply`:

```racket
(define apply
    (λ(f measure)
        (if (or (atom? f) (atom? measure)) nothing (just ((cdr f) (cdr measure))))))

(apply (apply (just multiply) (measurement 2)) (measurement 3))
```

Let's apply a `log` function onto this chain, like so:

```racket
(define log (lambda(x) (printf "Got here with ~a\n" x) x))
(apply (just log) (apply (apply (just multiply) (measurement 2)) (measurement 3)))
```
This outputs:

```shell
Got here with 6
'(just . 6)
```

As an aside, note the similarity of the structure to `(log (multiply (multiply 2) 3))`.
What happens when we write:

```racket
(apply (just log) (apply (apply (just multiply) (measurement 2)) nothing))
```

```text
 Tracing the chain from the inside out:

   (just multiply)
        │
        │  apply (measurement 2)
        ▼
   (just (multiply 2))
        │
        │  apply 'nothing        ◄─ right side is 'nothing:
        ▼                           apply returns 'nothing at once
   'nothing
        │
        │  apply (just log)      ◄─ left side is 'nothing:
        ▼                           log is never called
   'nothing
```
{: .diagram}

We get `nothing`. This is because, at the application of the RHS of `multiply`, `apply` finds that the RHS is `nothing`, and short circuits by returning `nothing` straightaway; as a result, nothing in the rest of the chain is called, including `log`. So, we have a sort of short-circuiting already present. What if we wanted to return a `nothing` from `multiply` itself? Let's rework the example to motivate this: assume we define `divide` as curried division:

```racket
(define divide (curry /))
```

Now watch what happens when we do the following sequence of calls:

```racket
"monads.rkt"> (apply (just log) (apply (apply (just divide) (measurement 2)) (measurement 3)))
Got here with 2/3
'(just . 2/3)
"monads.rkt"> (apply (just log) (apply (apply (just divide) (measurement 2)) (measurement 0)))
/: division by zero [,bt for context]
```

This is expected behaviour for a divide-by-zero; what we'd like to do, however, is not throw errors, but return `nothing` when the divisor is zero. We can rewrite `divide` like so:

```racket
(define wrapping-divide
    (λ(dividend)
        (λ(divisor)
            (if (zero? divisor) nothing (just (/ dividend divisor))))))
```

This is great and all, but compare the type signatures of `divide` and `wrapping-divide` (assume `a` is the number type, not writing `Num a` which is what it would be in Haskell proper):

```haskell
divide::a -> a -> a
wrappingDivide::a -> a -> f a
```

We can rewrite `apply` to use `wrapping-divide`, but there's a problem; we can't write `wrapping-divide` just like `multiply`. Trace what happens if we use `wrapping-divide` as it stands:

```racket
(apply (apply (just wrapping-divide) (measurement 6)) (measurement 3))
(apply (just (wrapping-divide 6)) (measurement 3))
(just ((wrapping-divide 6) 3))
(just (just 2))

(apply (apply (just wrapping-divide) (measurement 6)) (measurement 0))
(apply (just (wrapping-divide 6)) (measurement 0))
(just ((wrapping-divide 6) 0))
(just nothing)
```

```text
 apply always wraps whatever the function returns. When the
 function already returns a box, that box gets boxed again:

   (wrapping-divide 6) 3  ─►  (just 2)   ──wrap──►  (just (just 2))
   (wrapping-divide 6) 0  ─►  'nothing   ──wrap──►  (just nothing)

     ┌──────┬──────────────────┐       ┌──────┬─────────┐
     │ just │ ┌──────┬─────┐   │       │ just │ nothing │
     │      │ │ just │  2  │   │       └──────┴─────────┘
     │      │ └──────┴─────┘   │       "a value which is
     └──────┴──────────────────┘        no value"

 What we want: the function makes the box, and apply hands it on

   (wrapping-divide 6) 3  ─►  (just 2)   ──as is──►  (just 2)
   (wrapping-divide 6) 0  ─►  'nothing   ──as is──►  'nothing
```
{: .diagram}

Ideally, we want `(just 2)` and `nothing` in the above results. To get the above to work uniformly:

- Every step in `apply` must return a box. This means even the intermediate functions which are returned.
- `apply` cannot do any wrapping itself.

Trace out the sequence of running the original `(apply (just log) (apply (apply (just multiply) (measurement 2)) (measurement 3)))`:

- `multiply` is wrapped (in `(just multiply)`)
- In `apply`:
    - Unwrap `('just . multiply)` into `multiply`
    - Unwrap `('just . 2)`
    - Run `(multiply 2)`
    - Wrap `(multiply 2)` into `('just . (multiply 2))`
    - Next `apply` runs

Remember that `apply` always takes in a box, and returns a box. The box construction so far was being done by `apply` itself, but now the function (`wrapping-divide` in this case) will be returning the box. Thus, `apply` simply returns the result of the fully evaluated function. But that is not the only thing that needs to be wrapped in the `apply` chain. Remember that `apply` expects a wrapped `multiply`; it also expects and emits a wrapped `(multiply 2)`. Now that `apply` no longer does these things, the function needs to be responsible for returning its curried versions in boxes. That is, we need to write `wrapping-divide` like so:

```racket
(define wrapping-divide
    (just (λ(dividend)
        (just (λ(divisor)
            (if (zero? divisor) nothing (just (/ dividend divisor))))))))

(define new-apply
    (λ(fn measure)
        (if (or (atom? fn) (atom? measure)) nothing ((cdr fn) (cdr measure)))))
```

We can run the following:

```shell
"monads.rkt"> (new-apply (new-apply wrapping-divide (measurement 2)) (measurement 3))
'(just . 2/3)
"monads.rkt"> (new-apply (new-apply wrapping-divide (measurement 2)) (measurement 0))
'nothing
```

This is not something you could have done with a function which doesn't return a box, because the representation of `nothing` exists outside of that function (and a statically typed system would prevent you from doing it anyway). Also, importantly, the function is now capable of influencing the control flow of the chain, i.e., it can cause the chain to abort or continue depending upon the value it returns. You can keep extending the chain like so:

```racket
(new-apply (new-apply wrapping-divide (new-apply (new-apply wrapping-divide (measurement 2)) (measurement 3))) (measurement 5))
```
A box type construction like this, where the function (which side it is depends upon the convention) takes in the core type, and returns the boxed type, is a **Monad**.

For monads, the combining function is called `bind`, i.e., `new-apply` by rights should be called `bind`.

<div class="callout large" markdown="1">

### Characteristics of Monads
- Monads allow for **function composition over a box**.
- Monads allow you to **run a sequence of transformations (1-arity unboxed functions) on a boxed value**. Each transformation can (potentially) use the core output of the previous step to determine what logic to run. This is why monad syntax in Haskell looks like a pipeline `(Just x) >>= transform_1 >>= transform_2 >>= transform_3`; compare with `(transform_3 . transform_2 . transform_1) x` (note that `transform_1` runs first in both cases, even though the plain composition has the argument order inverted).
- When combining monads, the RHS box is not known until the RHS function (with the LHS core typed-value as its input) is evaluated.
- Monad `bind` only knows about the structure of the box; it is not allowed to know anything about the inner computational type, including what the actual computational type is.
- Monad types must have a sensible `pure` interface function.

</div>

```haskell
apply::f (a -> b) -> f a -> f b
bind::f a -> (a -> f b) -> f b
```
In our `new-apply`, the order of application is inverted; the reason the orders of `apply` and `bind` are not the same is because of the conceptual fit of these constructions to their natural use cases.


Monad's `bind` can inspect the left hand side fine; for the right hand side, it has to evaluate the RHS function with the core output of the LHS box. This has an important effect; if the LHS box represents an error (i.e., there is no valid core value), `bind` has nothing to pass to the RHS function, and thus has no way to evaluate the RHS function, and thus has no way to combine the LHS and RHS, and thus must necessarily abort early.

This is one of the key reasons **applicatives can continue on failure (but don't need to); even if LHS is a failure, the RHS, being independent and having already been evaluated, can be combined with the LHS**.

This is a key reason why we can say that **all monads are applicatives**, but not all applicatives are monads, i.e., there are some applicatives which cannot be written as monads (primarily because of the **RHS >---depends upon---> LHS** dependency).

```text
 Applicative: every input exists before anything is combined

   (just f)    (just 2)    (just 3)     ◄─ all already evaluated
      │           │           │
      └── apply ──┘           │
            │                 │
            └───── apply ─────┘
                     │
               (just ((f 2) 3))

 Monad: each step is decided using the previous step's value

   (just 2) ══bind══► step-1 ══bind══► step-2 ══► (just ...)
                        ▲                ▲
                   receives 2,      receives step-1's
                   returns a box    value, returns a box

   'nothing ══bind══► step-1       no value to hand to step-1,
                   ×               so the chain has to stop
```
{: .diagram}

This is the most important question for you to answer when deciding whether to use applicatives or monads:

<div class="callout large" markdown="1">
**Question: Does each step of your transformation depend upon the result of the previous step?**

If yes, you want a monad. If not, an applicative or a functor would suffice.
</div>

## Relating monads and applicatives: An imprecise mental model

I initially adopted a mental model to not have to worry about the differences between applicatives and monads too much, until I got comfortable with them.

<div class="callout large" markdown="1">
**Monads are just applicatives whose mapping functions return wrapped values directly**.
- `bind` doesn't wrap the result itself.
- **As long as you are not worried about statically typing**, this can be a good (if imprecise) starting point to think about relating applicatives and monads.
</div>

The idea is that you can put whatever you want in the boxes; as long as you treat one side as the curried function consistently, and that side always has an appropriate curried function, you should be fine. But monads and applicatives have different use cases (though nothing prevents mixing and matching).

```text
 The boxes can hold anything, as long as the two sides line up:
 the LHS box holds a function which accepts what the RHS box holds.

      LHS                  RHS
   ┌──────┬─────┐       ┌──────┬─────┐
   │ just │  f  │ +     │ just │  x  │    f must accept x
   └──────┴─────┘       └──────┴─────┘

 Applicative apply: unwrap both, call f, then wrap what f returns

   (just f) + (just x) ──unwrap──►  (f x) = y  ──wrap──►  (just y)

 Monad bind: unwrap both, call f, and return the box f made

   (just f) + (just x) ──unwrap──►  (f x)  ──as is──►  (just y)
                                      ▲                or 'nothing
                                      └── f, not bind, picks the box
```
{: .diagram}

There are lots of ways to write monads, depending upon how much of the internal plumbing you wish to expose. However, if you are using Haskell, there are specific conventions which, if followed, would make writing and using them much more pleasant.

Take the following example of adding two boxed numbers (`maybe-bind` is the curried version of `new-apply` above):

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

```text
 Each step returns a box holding the next function, so it lines
 up with the next argument box:

   maybe-add-1
   = (just λx.(just λy.(just (+ x y))))     (just 3)
         │                                     │
         └──────────────────┬──────────────────┘
                            │ maybe-bind
                            ▼
                 (just λy.(just (+ 3 y)))      (just 4)
                            │                     │
                            └──────────┬──────────┘
                                       │ maybe-bind
                                       ▼
                                   (just . 7)
```
{: .diagram}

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
            (just (+ x y))))))))

(maybe-add-2 (just 3) (just 4))   ; '(just . 7)
```

Both versions are useful examples (I hope) of different ways of expressing the same monad.

Note that the type signatures of the two `bind` functions are almost exactly the same, save the argument ordering, and the boxed/unboxed function.

```haskell
maybeBind::f (a -> f b) -> f a -> f b
bindm::f a -> (a -> f b) -> f b
```

Ultimately, however, this mental model is not very profitable for day-to-day work, because you will invariably use a strong type system together with a signature like `bindm` (not `maybeBind`), which dovetails with the idea of a set of sequentially dependent (necessarily 1-ary) transformations running on a starting box.

## Computing with Monads: Independent nested monad chains

It's easy to have any arbitrary branching flow using monads, without using any specialised monad type. Let's write the **Identity Monad**, and use it to write some arbitrary interest calculation logic.

```racket
(define id (λ(x) (cons 'id x)))
(define bind-i (λ(i f) (f (cdr i))))

(define pure id)
(define bind bind-i)

(define tell (λ(msg) (λ(data) (pure data))))

(define calculate-interest
    (λ(amt-i interest-i)
        (bind
            (bind amt-i (tell "Entering logic..."))
            (λ(amt)
                (if (< amt 500)
                    (bind
                        (bind
                            (bind interest-i (λ(interest) (pure (* amt (/ interest 2)))))
                            (λ(reduced-amt) (pure (/ reduced-amt 2))))
                        (tell "Interest rate was reduced!!")
                    )
                    (bind
                        (bind interest-i (λ(interest) (pure (* amt (+ (* interest 2) 10)))))
                        (tell "Interest was hiked!")))))))
```

There are three monad chains in the above example, two of them nested inside the first:

- The top chain `(bind (bind amt-i (tell ...)) (λ(amt) ...))` has two steps: it logs that we are entering the logic, then decides what to do based upon the amount.
- The chain for the `then` part of `(if (< amt 500) ...)` has three steps: it calculates the reduced amount, halves it, and logs that the interest rate was reduced.
- The chain for the `else` part has two steps: it calculates the hiked amount, and logs that the interest was hiked.

```text
 (calculate-interest (pure 200) (pure 0.5))

   bind amt-i  ································ chain 1, step 1
     │  (tell "Entering logic...")
     ▼
   bind  ······································ chain 1, step 2
     │  (λ(amt) ...), amt = 200
     ▼
   (< amt 500) ?
     │  yes                            │  no
     ▼                                 ▼
   bind interest-i  ·· chain 2       bind interest-i  ·· chain 3
     │  200 * (0.5 / 2) = 50.0         │  amt * (interest * 2 + 10)
     ▼                                 ▼
   bind  ············· chain 2       bind  ············· chain 3
     │  50.0 / 2 = 25.0                │  tell "Interest was hiked!"
     ▼                                 ▼
   bind  ············· chain 2       (pure ...)
     │  (tell "Interest rate was reduced!!")
     ▼
   (pure 25.0)
```
{: .diagram}

```racket
(define pure-log (λ(x) (cons (λ(tail) tail) x)))
(define bind-log
    (λ(i f)
        (let* (
                (result (f (cdr i)))
                (bind-log-entries (λ(tail) (cons (format "Result was ~a" (cdr result)) tail)))
                (new-log-entries (car result))
                (previous-log-entries (car i))
             )
             (cons (λ(tail) (previous-log-entries (new-log-entries (bind-log-entries tail)))) (cdr result)))))

(define pure pure-log)
(define bind bind-log)
(define tell (λ(msg) (λ(data) (pure data))))
```

Trying this out with the following invocation gives us:

```racket
"monads.rkt"> ((car (calculate-interest (pure 200) (pure 0.5))) '())
'("Result was 200" "Result was 50.0" "Result was 25.0" "Result was 25.0" "Result was 25.0")
```

This will seem odd, until you realise that the logging reflects the nesting of the `bind-log`s. Each `bind-log` writes the log of the box it was given first, then the log of the box its function returned, and only then its own message. So the inner `bind-log`s write first, and the outermost one (step 2 of the top chain) writes last. Note that the `tell` steps produce messages too ("Result was 200", and the second "Result was 25.0"): `bind-log` logs every `bind`, whether we wanted a message there or not.

```text
   bind (chain 1, step 2)                          writes last
   │
   │  bind (chain 1, step 1)
   │  │  (tell "Entering logic...")  ─►  (pure 200)
   │  └─► log "Result was 200"                     (1)
   │
   │  amt = 200, so the "then" branch runs:
   │
   │  bind (chain 2, step 3)
   │  │
   │  │  bind (chain 2, step 2)
   │  │  │
   │  │  │  bind (chain 2, step 1)
   │  │  │  │  interest = 0.5  ─►  (pure 50.0)
   │  │  │  └─► log "Result was 50.0"              (2)
   │  │  │  50.0 / 2  ─►  (pure 25.0)
   │  │  └─► log "Result was 25.0"                 (3)
   │  │  (tell "Interest rate was reduced!!")  ─►  (pure 25.0)
   │  └─► log "Result was 25.0"                    (4)
   │
   └─► log "Result was 25.0"                       (5)

 Each bind-log writes the log of its input box, then the log of
 its function's box, then its own message.
```
{: .diagram}
In the above, we have `bind` doing the logging itself; we'd however like to log specifically where we want, and not have `bind-log` enforce logging. We can do better, by adding a `tell` function which emits what we ask it to, and passes any data it gets unchanged. The binding function stops being responsible for logging.

```racket
(define pure-log2 (λ(x) (cons (λ(tail) tail) x)))
(define bind-log2
    (λ(i f)
        (let* (
                (result (f (cdr i)))
                (new-log-entries (car result))
                (previous-log-entries (car i))
             )
             (cons (λ(tail) (previous-log-entries (new-log-entries tail))) (cdr result)))))

(define pure pure-log2)
(define bind bind-log2)
(define tell (λ(msg) (λ(data) (cons (λ(tail) (cons msg tail)) data))))
```
We can run the same `calculate-interest` with these definitions, and see the following:

```shell
"monads.rkt"> ((car (calculate-interest (pure 200) (pure 0.5))) '())
'("Entering logic..." "Interest rate was reduced!!")
"monads.rkt"> ((car (calculate-interest (pure 600) (pure 0.5))) '())
'("Entering logic..." "Interest was hiked!")
```
## Why do we use Monads?

There are many use cases for monads; they are a programming pattern rather than a solution to a single problem. You have probably used monads already without realising:

- If you have used `Optional` in Java, you have used a monad: `flatMap` is `bind`.
- You may have already built monadic / applicative constructions without calling them that. If you have written an in-memory data processing pipeline consisting of a bunch of functions, each feeding its result to the next, you may have written a monad already.
- If you have accumulated the success / error results of a set of validations, you may have simulated an applicative (if the validations are independent of each other) or a monad (if each validation depends upon the result of the previous one).

What do they buy you? Look at what changed between the three runs of `calculate-interest` above: nothing in `calculate-interest` itself. We only redefined `pure`, `bind`, and `tell`. The same business logic ran with the Identity monad and then with two different logging monads, and it picked up a log without a single change.

This is the main reason to use monads: **they separate what your computation does from how each step is connected to the next**. Each step only says "take this value, decide what to do, return a box". `bind` decides what "connecting to the next step" means:

- With **Maybe**, it means "continue only if there is a value". A `nothing` stops the rest of the chain, and none of the steps need to check for it.
- With **Identity**, it means "just continue". This is plain function composition.
- With the **logging** monad, it means "continue, and carry forward everything that has been logged so far".

Without monads, these concerns leak into the business logic: every step checks for `nothing`, or takes and returns a log alongside its real result. Monads move that plumbing into one place (`bind`), so that it is written once, and the steps stay small, single-purpose functions.

The other reason is the question we asked earlier: a monad lets **each step decide what happens next, based on the result of the previous step**. The shape of an applicative computation is fixed before it runs; the shape of a monadic computation can change as values become available, like the `(if (< amt 500) ...)` in `calculate-interest`, which picks an entirely different chain depending upon the amount.

We will revisit use cases for monads in the follow-up post, when we look at concrete applications of monads, beyond `Maybe`.

## Up Next

- Why not all Applicatives are Monads: An example
- Computing with Monads: composing monads with Monad Transformers
- Building deferred monad structures using Kleisli composition
- What wrapping and unwrapping looks like for other applicative / functor / monads: `fmap`
- Ordering of `>>=` and `<*>`, and their inverted `=<<` and `<**>` counterparts
- State Monad
    - What is the box here? (It's the function, but it's not wrapping a value in the conventional sense)
    - What is the value being "encapsulated"? (HINT: It's the output of the state transformer)
    - Both sides run state transformers
    - Aside: how is it different from Maybe arithmetic operator application? (HINT: operators combine LHS and RHS, so depending upon which operator (), here LHS + RHS run their own operations, with LHS feeding into RHS)
    - Right hand side state transformer is dynamically determined
