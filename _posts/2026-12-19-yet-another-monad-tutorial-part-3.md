---
title: "Yet another Monad tutorial: Part Three"
author: avishek
usemathjax: true
mermaid: false
tags: ["Monads", "Applicatives", "Functional Programming", "Haskell"]
draft: false
published: true
---

_In this post, we continue with State-based constructions: an applicative which uses a recursive definition to keep applying a State Transformer until it fails, and how lazy evaluation keeps that recursion from running away. We then look at why some functors cannot be applicatives, and why some applicatives cannot be monads, using small boxes built to break in instructive ways. Instead of listing the functor, applicative, and monad laws as a checklist, we frame them as rules for refactoring code safely. Next, we look at Kleisli composition (the fish operator `>=>`) as a way to build monad chains without an initial argument. Finally, we address some frequently asked questions._

- [Part One: Functors, Applicatives, and Monads in Lisp]({% post_url 2026-12-15-yet-another-monad-tutorial-part-1 %})
- [Part Two: State Transformers]({% post_url 2026-12-19-yet-another-monad-tutorial-part-2 %})
- [Part Three: Recursion, Laws, and Kleisli Composition (this one)]({% post_url 2026-12-19-yet-another-monad-tutorial-part-3 %})

Note: I will only use Haskell for this article.

* TOC
{:toc}

## Infinite State Applicatives using recursive functions

In [Version 3: An operator for ergonomics]({% post_url 2026-12-19-yet-another-monad-tutorial-part-2 %}#version-3-an-operator-for-ergonomics), we saw how to get an operator to be applied countlessly. We did this by creating a new operator which kept converting the left hand side static box term into a function by `fmap`. We will build on top of this idea to run a similar chain, but the stop condition is based on some condition, i.e., we will not be constructing the chain by hand.

For this recursion exercise, we will use a very simple problem to focus on the mechanism of the recursion rather than the complexity of the solution itself. We wish to create a list of the first _n_ natural numbers, reversed. That is, given `5`, we want to get `[5, 4, 3, 2, 1]`. In its simplest form, we could write something like:

```haskell
countDown::(Eq a, Num a) => a -> [a]
countDown 0 = []
countDown n = n : countDown (n - 1)
```

Let's write out an initial version of `many`. This will be an infinite loop.

```haskell
many::Applicative f => f a -> f [a] 
many x = pure (:) <*> x <*> many x
```

You can run the above with `many (Just 20)` (remember to break out of it, since this will never stop). If you trace its execution, you'd get:

```haskell
pure (:) <*> Just 20 <*> many (Just 20)
pure (:) <*> Just 20 <*> (pure (:) <*> Just 20 <*> many (Just 20))
pure (:) <*> Just 20 <*> (pure (:) <*> Just 20 <*> (pure (:) <*> Just 20 <*> many (Just 20)))
-- ...and so on
```

To terminate this chain, we need two things common to any recursive process:

- Something to check for a stop condition
- Something to modify the data at each recursive stage, so that it gets closer to the stop condition

The first requirement is straightforward; the second one requires us to perform some computation between the operators. But currently we have only static `Maybe` boxes in the expression. We need to thus migrate the monad to use functions; as it turns out, using the state transformer works.

We will do both in one go; let's write the state transformer (the bog-standard definition will do):

```haskell
newtype MyST s a = ST (s -> [(a, s)])
app (ST fn) state = fn state
```

We also need to make it into an applicative type, so this means implementing the `Functor` and `Applicative` typeclasses. They are just bog-standard implementations of the actual Haskell standard state transformer type:

```haskell
instance Functor (MyST s) where
  fmap g (ST fn) = ST (\inp -> case (fn inp) of
                              [] -> []
                              [(v, s')] -> [(g v, s')]
                      )

instance Applicative (MyST s) where
  pure x = ST (\s -> [(x, s)])
  sf <*> sx = ST(\inp -> case (app sf inp) of
                      [] -> []
                      [(fv, fs)] -> app (fv <$> sx) fs
      )
```

Next, we need an `Either` or `Alternative` operator. In fact, we can make `alternative` apply to all Applicative types, by putting it in a typeclass:

```haskell
class Applicative t => Alternate (t::Type -> Type) where
  empty::t a
  alternative::t a -> t a -> t a
```

`empty` is the box representing failure; we won't need it here, but it completes the definition.

We will also need to make MyST implement the `Alternate` typeclass. The idea is straightforward; the left side is evaluated first, and its evaluated value and state are returned if it's not semantically falsy (in this case, `[]`). If it is, though, the evaluated right side's value and state are returned. The full 'alternative' expression will also be built as a state transformer over the left and right hand sides, because the input is not known till runtime.

```haskell
instance Alternate (MyST s) where
    empty = ST (\_ -> [])
    alternative lhs rhs = ST (\inp ->
                              case (app lhs inp) of
                                [] -> app rhs inp
                                res -> res
                           )
```

If we were to build a composite ST out of this, we need to decide what the state and value channels carry.

- The state being carried along is the argument in `countDown`. This should make sense because that is the only input to the ST.
- The value being emitted by the ST would be the value that needs to be prepended to the rest of the to-be-generated list.
- The `cons`ing part of the work will be done by `many`. The version we wrote earlier never stops, so we plug the stop condition into it using `alternative`: if the left side fails, we fall back to `pure []`, which ends the list.

```haskell
many::Alternate f => f a -> f [a]
many st = alternative (pure (:) <*> st <*> many st) (pure [])
```

Note that `many` still works for any type which implements `Alternate`, not just our state transformer.

Now the decrementing part:

```haskell
someST2 = ST (\s -> case s of
                      0 -> []
                      _ -> [(s, s-1)])
```

`someST2` emits the current state as its value, and passes on the state decremented by one. When the state reaches `0`, it emits `[]` (no value, no state), which is what makes `alternative` fall back to `pure []`.

Every new state transformer down the line receives as its state input a decremented input state of the immediate upstream ST. 

```text

                          many st  =  alternative (pure (:) <*> st <*> many st) (pure [])
        ┌───────────────────────────────────────────────────────────────────────────────────────────────────────────────┐
        │                                                                                                               │
        │     LHS: pure (:) <*> st <*> many st                                                                          │
        │   ┌───────────────────────────────────────────────────────────────────────────────────┐                       │
        │   │                                                                                   │                       │
        │   │     ┌──────────┐   (:)                    ┌─────────┐         ┌─────────┐         │     ┌─────────────┐   │
        │   │     │          │─────────────────────────▶│         │         │         │         │     │             │   │
        │   │     │          │                          │         │ (n:_)   │         │         │     │ alternative │   │
State n─│─┬─│────▶│ pure (:) │                          │   n:_   │────────▶│         │ n : rest│     │             │   │
        │ │ │     │          │                    ┌────▶│         │         │ n:rest  │─────────│────▶│             │───│────────────▶ Value
        │ │ │     │          │──┐                 │     │         │         │         │         │     │ LHS gave a  │   │
        │ │ │     └──────────┘  │                 │     └─────────┘         │         │         │     │ result?     │   │
        │ │ │                   │                 │                         │         │         │     │             │   │
        │ │ │                   │   ┌─────────┐ n │                         └─────────┘         │     │ yes: LHS    │   │
        │ │ │                   │n  │         │───┘                              ▲              │     │ no:  RHS    │   │
        │ │ │                   └──▶│   st    │n-1                               │              │     │             │   │
        │ │ │                       │         │────▶+.............+              │              │     │             │   │
        │ │ │                       └─────────┘     :   many st   :   rest       │              │     │             │   │
        │ │ │                                       :             :──────────────┘              │     │             │   │
        │ │ │                                       : (lazy, not  :                  State s'   │     │             │   │
        │ │ │                                       :  expanded)  :─────────────────────────────│────▶│             │───│────────────▶ State'
        │ │ │                                       +.............+                             │     │             │   │
        │ │ └───────────────────────────────────────────────────────────────────────────────────┘     │             │   │
        │ │   RHS: pure []                                                                            │             │   │
        │ │                         ┌───────────┐                                                     └─────────────┘   │
        │ │                         │           │               []  (Value)                              ▲   ▲          │
        │ └────────────────────────▶│  pure []  │────────────────────────────────────────────────────────┘   │          │
        │                           │           │────────────────────────────────────────────────────────────┘          │
        │                           └───────────┘               n  (State)                                              │
        └───────────────────────────────────────────────────────────────────────────────────────────────────────────────┘

```
{: .diagram}

[![One step of many wiring, with the recursive call evaluated lazily](/assets/images/monad-tutorial-part-3-many-st-wiring.svg){: style="max-width: 100%; height: auto;"}](/assets/images/monad-tutorial-part-3-many-st-wiring.svg){: target="_blank" title="Click to open full size"}

Putting all the code above together, we get:

```haskell
import Data.Kind (Type)

newtype MyST s a = ST (s -> [(a, s)])
app (ST fn) state = fn state

instance Functor (MyST s) where
  fmap g (ST fn) = ST (\inp -> case (fn inp) of
                              [] -> []
                              [(v, s')] -> [(g v, s')]
                      )
someST2 = ST (\s -> case s of
                      0 -> []
                      _ -> [(s, s-1)])

many::Alternate f => f a -> f [a]
many st = alternative (pure (:) <*> st <*> many st) (pure [])

instance Applicative (MyST s) where
  pure x = ST (\s -> [(x, s)])
  sf <*> sx = ST(\inp -> case (app sf inp) of
                      [] -> []
                      [(fv, fs)] -> app (fv <$> sx) fs
      )

class Applicative t => Alternate (t::Type -> Type) where
  empty::t a
  alternative::t a -> t a -> t a

instance Alternate (MyST s) where
    empty = ST (\_ -> [])
    alternative lhs rhs = ST (\inp ->
                              case (app lhs inp) of
                                [] -> app rhs inp
                                res -> res
                           )
```

The important thing to note is that we can write this recursive definition of `many` because Haskell lazily evaluates the full ST chain. Imagine what would happen if it eagerly tried to evaluate the whole chain:

```haskell
many st = alternative (pure (:) <*> st <*> many st) (pure [])
many st = alternative (pure (:) <*> st <*> (alternative (pure (:) <*> st <*> many st) (pure []))) (pure [])
many st = alternative (pure (:) <*> st <*> (alternative (pure (:) <*> st <*> (alternative (pure (:) <*> st <*> many st) (pure []))) (pure []))) (pure [])
-- ... infinitely!!!
```

It would recurse infinitely. Instead the recursive `many st` expression is deferred for evaluation, till the applicative operator catches a `[]` emitted by an ST which encounters `0` in its input state, and thus emits `[]` (no output value, no output state).
To illustrate more concretely, assume that at any stage in the recursion, the input state to `alternative` is `5`. Then, the following steps happen in one invocation of `many`:

```text
                                    ┌───────────── 2) "st" returns [(5, 4)] 
                                    │   ┌───────── 3) "<*>" sees [(5, 4)], evaluates "many st"
                                    ▼   ▼
many st = alternative (pure (:) <*> st <*> many st) (pure [])
                                    ▲        ▲ 
                1) "st" gets 5 ─────┘        └──── 4) "many st" is evaluated and expanded
```
{: .diagram}

OK? Alternatively, if the input state to `alternative` is `0`, the following sequence of events happens:

```text
                                    ┌───────────── 2) "st" returns [] 
                                    │   ┌───────── 3) "<*>" sees [], returns []
                                    ▼   ▼
many st = alternative (pure (:) <*> st <*> many st) (pure [])
                                    ▲        ▲       ▲
                1) "st" gets 0 ─────┘        │       └──── 5) "alternative" sees [], runs "pure []", returns [([], 0)]
                                             └──── 4) "many st" is never evaluated
```
{: .diagram}


## Why some Functors cannot be Applicatives

Important reminder: a type isn't an Applicative on its own. It's the type *together with* a particular `pure` and `<*>` that makes an Applicative, so the same type can be lawful with one choice and not with another.

Consider a box which contains the value you want, plus an arbitrary string that you specify.

```haskell
data Circle a = Circle a String deriving Show
c = Circle 10 "My Circle"
```

Maybe you want to modify the radius of this `Circle` with fmap, so you define `fmap` like so:

```haskell
instance Functor Circle where
    fmap g (Circle r label) = (Circle (g r) label)
fmap (+ 10) (Circle 10 "Label")
```

Question: when we write the `fmap` definition to construct the new `Circle`, how do we know the label of this new structure?
Well, we don't need to, because we can simply pick the `label` of the original `Circle` structure.

Now, suppose we want to treat `Circle` as an applicative, and do the same thing again, i.e., add `10` to its radius, but applicatively. We would write:

```haskell
pure (+ 10) <*> Circle 10 "MyCircle"
```

This means, we need to write `pure` to be able to box our function:

```haskell
instance Applicative Circle where
    pure x = Circle x (what label should I put here? There is no default label!!!)
    (Circle f fLabel) <*> (Circle r xlabel) = Circle (f r) (what do I do with "flabel" and "xlabel"???)
```

OK, you say, maybe we can just concatenate the two labels naively; while we are at it, we pick a "default" label. So we can then write:

```haskell
instance Applicative Circle where
    pure x = Circle x "DefaultLabel"
    (Circle f fLabel) <*> (Circle r xlabel) = Circle (f r) (fLabel ++ xlabel)
```

This will work, but it's not an applicative. This is because applicative types have to follow certain laws. In this case:

```haskell
pure id <*> mx = mx
pure f <*> pure x = pure (f x)
```
The code below shows how the law is violated:

```haskell
-- LHS of Identity Law
ghci> pure id <*> Circle 10 "MyCircle"
Circle 10 "DefaultLabelMyCircle"

-- RHS of Identity Law
ghci> Circle 10 "MyCircle"
Circle 10 "MyCircle"

-- LHS of Homomorphism Law
ghci> pure (+10) <*> pure 20::Circle Int
Circle 30 "DefaultLabelDefaultLabel"

-- RHS of Homomorphism Law
ghci> pure ((+10) 20) ::Circle Int
Circle 30 "DefaultLabel"
```

As you can see, the LHS and the RHS do not match up in either case.
Note: `Circle` becomes a lawful Applicative if the default label is the empty string `""`. Whether `""` is a useful default is up to you. So it's this *instance* that breaks the laws, not the `Circle` type.

For a type that can't be made an Applicative without changing its structure, look at `Data.Map`.

## Why some Applicatives cannot be Monads

Important reminder: likewise, a type is a Monad only together with a particular `pure` and `>>=`.

A box which does not store a value for its core type, cannot be a monad, because monadic composition needs the LHS core type value to decide what the right hand side box will be. Take the simplest example, an empty `Box`.

```haskell
data Box a = Box deriving Show

instance Functor Box where
    fmap _ _ = Box

instance Applicative Box where
    pure x = Box
    mf <*> mx = Box

instance Monad Box where
    (Box ???) >>= f = f ???
          ▲              ▲
          └──────────────┘
   (What do we unbox to pass to "f"???)
```

Strictly, `Box` *can* be made a lawful monad: defining `Box >>= f = Box` satisfies the laws, because every `f` must return `Box` anyway. As with `Circle` in the [section above](#why-some-functors-cannot-be-applicatives), I'm using it to build intuition, not as a strict counterexample. For a type that truly can't be a monad, see `Const`.
This is also why in a `Maybe` monadic chain, if the LHS is `Nothing`, `>>=` has to short circuit, because `Nothing` carries no core type data to make a decision about the next monad in the chain (you can do something else in that situation to continue, but that would not make `Maybe` a monad).

## Laws are Refactoring Rules

You will notice that I've avoided pedantically listing down laws like a checklist in any of the monad posts so far. The reason is simple: I hate remembering laws, and they do not assist in building any kind of intuition (except for the most intuitive ones). I think only language lawyers love these things.

But there is a more useful way of framing the laws in a way that may motivate programmers actually using these techniques; namely, that these are rules for refactoring code using these techniques in a safe manner.

```haskell
-- FUNCTOR LAWS --
fmap id mx = mx
fmap (f.g) x = ((fmap f).(fmap g)) x

-- APPLICATIVE LAWS --
pure id <*> mx = mx
pure f <*> pure x = pure (f x)
mf <*> (mg <*> mx) = ((.) <$> mf <*> mg) <*> mx

-- The two below are the same shape, but in the first one,
-- mx can have an effect, so it will run first on RHS.
mf <*> mx = (flip ($) <$> mx) <*> mf 

-- If we assume that `mx = pure x`, then we can rewrite the above like the following:
mf <*> pure x = pure ($ x) <*> mf

-- MONAD LAWS --
pure x >>= f = f x

-- mx's context and pure's context combine, pure contributes nothing, so mx's context remains on the RHS
mx >>= pure = mx
(mx >>= f) >>= g = mx >>= (\x -> f x >>= g)
```

For good measure, some generic identities are shown below:

```haskell
-- Applicative with bind and fmap
mf <*> mx = mf >>= \f -> fmap f mx

-- Applicative with bind and pure
mf <*> mx = mf >>= \f -> (mx >>= \x -> pure (f x))

-- Functor with applicative and pure
fmap f mx = pure f <*> mx

-- Kleisli composition (see below)
f >=> g = \x -> f x >>= g
```

(I may expand this section later.)

## Composing functions monadically: Kleisli Composition

Monadic composition assumes that the left side is the data that will undergo a transformation decided by the right hand side function. Let's write a fictitious `bind` to derive an alternative way of composing a monad chain.

Note that I call this definition of `bind` fictitious because real implementations have cases where they directly return a monad representing failure or alternatives, without unwrapping. The intuition still holds, however.

```haskell
unwrap::m a -> a
bindu::(m a -> a) -> m a -> (a -> m b) -> m b
bindu unwrap ma f = f (unwrap ma)

bind::m a -> (a -> m b) -> m b
bind = bindu <some-unwrap-function>
```

Armed with this generic definition of `bind`, we can follow the chain of reasoning as below (note that the below has valid Haskell expressions, but isn't straight up compilable in GHC; it is more of a derivation):

```haskell
(>>=)::m a -> (a -> m b) -> m b
ma >>= f >>= g = bind ma f >>= g
= f (unwrap ma) >>= g
= f a >>= g
= (\x -> f x >>= g) a
= (f >=> g) a
```

where `>=>` is the **"fish"** operator, or the **Kleisli compositor**, defined as:

```haskell
(>=>)::(a -> m b) -> (b -> m c) -> (a -> m c)
f >=> g = \x -> f x >>= g
```

This allows us to use `>=>` to create a monad chain absent the initial data argument, so that this construction can be passed around freely before use; when the argument is provided, the following points hold:

- The argument doesn't need to be boxed into a monad: the bare value suffices. 
- The argument is passed in as simple function application, i.e., `(f >=> g) x`, not monadic composition.
- If you have access to the value as a monad already, you can simply write: `ma >>= (f >=> g)`

## FAQ: Is applicative composition (`<*>`) associative?

**The short answer is no.**
Associativity is the property saying that:

```haskell
(mf <*> ma) <*> mb = mf <*> (ma <*> mb)
```

Remember the vanilla analog of the applicative `mf <*> ma`: it is `f a`, which is basic function application. In the basic case, `mf <*> (ma <*> mb)` translates to `f (a b)`, which doesn't make sense because `a` and `b` are both operands (there may be some type where `a` is actually a function which takes in `b`, but that is not a generally applicable fact).

Assume that the first two terms are wrapped functions instead, and only the third one is data. Then, does it hold?
The answer is no, but another form holds:

```haskell
mf <*> (mg <*> ma) = ((.) <$> mf <*> mg) <*> ma
```

## FAQ: Is Monadic composition (`>>=`) associative?

**The short answer is no.**
Associativity is the property saying that:

```haskell
(ma >>= fa) >>= fb = ma >>= (fa >>= fb)
```

What does hold is:

```haskell
(ma >>= fa) >>= fb = ma >>= (fa >=> fb)
(ma >>= fa) >>= fb = ma >>= (\a -> fa a >>= fb)
```

However, if we consider the Kleisli operator `>=>`, that is associative, i.e.:

```haskell
(f >=> g) >=> h = f >=> (g >=> h)
```

## FAQ: Differences between the flat `>>=` chain and the `do` form

Assume that `mx = pure x`, and consider the chain:

```haskell
mx >>= f >>= g
= (mx >>= f) >>= g
```
Because of the left associativity of `>>=`, the above code acts as if `f` created its own independent chain, got the result, and returned the monad, which is now fed to `g`. `g`'s composition is not nested inside `f`, so `g` cannot see `f`'s inputs (which it could have if it was inside `f`'s `do`, for instance). `g` never gets access to the original `x`.

Now consider the nested `do` form:

```haskell
do x <- mx
   do y <- f x
      g y

= mx >>= (\x -> f x >>= (\y -> g y))
```

Here, since `g` is chained with the result of `f x` inside the scope of `do x <- mx...`, it has access to the original `x` as well.

To drive home this point further, assume there is a function `h` which requires two arguments, and we want it to use both `x` and `y`, then we can write the `do` form as:

```haskell
do x <- mx
   do y <- f x
      h x y

= mx >>= (\x -> f x >>= (\y -> h x y))
```

Whereas there is no way for us to do the same using just the `mx >>= f >>= h` form; `h` is always only passed the result of the most immediate upstream result. It does not have access to any further upstream values.

## FAQ: What other Functor/Applicative/Monad-like structures are there?

In a word, many! I won't go into them, but it's worth noting several variations of the structures we have already looked at; specifically, the variations which do or do not have `pure` as part of their definition, specifically **Pointed**, **Semiapplicative**, and **Bind**.

This is mostly for academic interest. This FAQ originally arose from my asking the following sorts of questions:
- What happens when an applicative does not have a `pure`? Is it still a useful construct?
- What if a monad does not have a `pure`? Is it still a useful thing?
- Is there such a thing as a functor with a `pure`?

You can find a much more comprehensive diagram and rigorous discussion in the [Typeclassopedia](https://wiki.haskell.org/index.php?title=Typeclassopedia) page.

```text
                           Functor
                              │
              ┌───────────────┴───────────────┐
              ▼                               ▼
           Pointed                 Semiapplicative / Apply
     (Functor with pure)        ("Applicative without pure")
              │                               │
              └────────────┐     ┌────────────┴───────────┐
                           ▼     ▼                        ▼
    Monoid ◀───────────  Applicative                    Bind
                              │                ("Monad without pure")
                              │                           │
                              └─────────────┬─────────────┘
                                            ▼
                                          Monad
```
{: .diagram}

## Conclusion

We started with a recursive applicative, `many`, which only works because Haskell evaluates lazily: the recursive call sits in the wiring unexpanded, and is only opened up when an upstream state transformer actually produces a value for it. When the state runs out, `alternative` falls back to `pure []`, and the whole chain unwinds into a list.

We then built boxes designed to break. `Circle` showed that whether something is an applicative depends on the `pure` and `<*>` you pick, not just on the type. `Box` showed why a monad needs a value inside the box: `>>=` has to hand something to the next function so that it can decide what the next box is, and `Maybe` short-circuits on `Nothing` for exactly that reason.

Rather than memorising the laws, I find it more useful to read them as refactoring rules: they are what make it safe to inline, extract, or regroup pieces of a chain without changing what it does. The Kleisli composition is the cleanest way to see this for monads; with `>=>`, the monad laws reduce to "`pure` does nothing" and grouping doesn't matter.

As with the previous posts, the best way to make any of this stick is to take a small example, sketch out the wiring on paper, and trace a concrete input through it.

