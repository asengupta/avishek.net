---
title: "Yet another Monad tutorial: Part Three"
author: avishek
usemathjax: true
mermaid: false
tags: ["Monads", "Applicatives", "Functional Programming", "Haskell"]
draft: false
---

_In this post, we continue with more State-based constructions: an applicative which runs validations while accumulating errors instead of stopping at the first failure, one which uses recursive definitions to keep applying a State Transformer until it fails, and a State Monoid to contrast with the State Applicative. We'll then address some frequently asked questions about associativity, identities, the Functor-Applicative-Monad ladder, and how `do` differs from a flat `>>=` chain, and look at why some applicatives cannot be monads, and why some functors cannot be applicatives. Next, we'll look at Kleisli composition (the fish operator `>=>`) as an alternative notation to create argument-free monad constructions, and the laws that monads obey. Finally, we will see how to compose monads using Monad Transformers, because we might want to use properties of multiple monads on the same data._

Note: I will only use Haskell for this article.

* TOC
{:toc}

## Finite State Applicatives

This is an example of how to do validation while logging errors, and not stopping till all validations have run. The difference between this and Haskell's standard `Validation` is that this one uses a State Transformer for kicks, while Haskell's uses a simple sum type for the applicative type. The other difference is that the Haskell version runs immediately because there is no deferred code to be run, whereas this version does not run until an initial list of log entries has been provided.

```haskell
data MyOutcome t = MySuccess t | MyFailure String
  deriving Show

data Person = Person String Int deriving Show

type ValidationST t = [String] -> (MyOutcome t, [String])
checkName::String -> ValidationST String
checkName name = \log -> case name of
                          "" -> (MyFailure "name cannot be empty", log ++ ["name cannot be empty"])
                          name -> (MySuccess name, log)

checkAge::Int -> ValidationST Int
checkAge age log
                | age < 18 = (MyFailure "Cannot be less than 18", log ++ ["cannot be less than 18"])
                | otherwise = (MySuccess age, log)
purePerson p = \x -> (MySuccess p, x)

infixl 4 <%>
(<%>)::ValidationST (attrRight -> attrFinal) -> ValidationST attrRight -> ValidationST attrFinal
stp <%> stx = (\log -> let (vp, sp) = stp log
                           (vx, sx) = stx sp in
                                          case (vp, vx) of
                                            (MySuccess f, MySuccess x) -> (MySuccess (f x), sx)
                                            (MyFailure f, MySuccess _) -> (MyFailure f, sx)
                                            (MySuccess _, MyFailure f) -> (MyFailure f, sx)
                                            (MyFailure _, MyFailure f) -> (MyFailure f, sx)
                           )

o = purePerson Person <%> checkName "Mojo" <%> checkAge 10

```
## Infinite State Applicatives using recursive definitions

```haskell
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
dblDec = (\x -> x * 2) <$> someST2

manyST st = alternative (pure (:) <*> st <*> manyST st) (pure [])

instance Applicative (MyST s) where
  pure x = ST (\s -> [(x, s)])
  sf <*> sx = ST(\inp -> case (app sf inp) of
                      [] -> []
                      [(fv, fs)] -> app (fv <$> sx) fs
      )

alternative::(MyST s a) -> (MyST s a) -> (MyST s a)
alternative lhs rhs = ST (\inp ->
                              case (app lhs inp) of
                                [] -> app rhs inp
                                res -> res
                         )
```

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

## FAQ: Is Applicative's <*> associative?

The short answer is no.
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

## FAQ: Is Monadic composition (>>=) associative?

The short answer is no.
Associativity is the property saying that:

```haskell
(ma >>= fa) >>= fb = ma >>= (fa >>= fb)
```

What does hold is:

```haskell
(ma >>= fa) >>= fb = ma >>= (fa >=> fb)
(ma >>= fa) >>= fb = ma >>= (\a -> fa a >>= fb)
```

## FAQ: Identities

The first identity is where the applicative gets its name **"Monoidal Functor"**.

```haskell
mf <*> mx = mf >>= \f -> fmap f mx
mf <*> mx = mf >>= \f -> (mx >>= \x -> pure (f x))
fmap f mx = pure f <*> mx
f >=> g = \x -> f x >>= g
```

## FAQ: The Functor-Applicative-Monad Ladder
```text
            ____Functor____
           /               \
     Pointed    Semiapplicative / Apply
           \       /     \
Monoid ◀── Applicative   Bind
                   \     /
                    Monad
```

## FAQ: Differences between the flat `>>=` chain and the `do` form

`do` creates subchains (whose final result feeds back into the main chain). So `x >>= f1 >>= f2 >>= f3`. It's as if `f1` created its own independent subchain, got the result, and returned the monad, which is now fed to `f2`. Also, in this case, `f2`'s composition is not nested inside `f1`, `f3`'s composition is not nested inside `f2`, so `f3` cannot see `f1`'s inputs (which it could have if it was inside `f1`'s `do`, for instance).

## Monad / Applicative composition is always immediate, chain execution is type dependent

Take the state transformer; a complete monad chain or an applicative chain can be built, but the actual execution only happens when the final composite state transformer is fed an input state.
Wiring: `infixl`/`infixr` only decides the grouping, meaning which STs are combined with which, and so which value each function ends up applied to.
Evaluation: it's a dependency question, but in Haskell it starts from the demand, not from the input. When you ask for the result, Haskell works backwards to whatever that result depends on. Following those dependencies always leads to the leftmost ST first, because |^| runs stf s before stx: the right side needs the left side's output state. So the data flows forward from the outside input, but only as far as something actually needs it. If you ask only for the final balance, for example, the log functions are never applied at all.

## Why some Applicatives cannot be Monads
## Why some Functors cannot be Applicatives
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

Armed with this generic definition of bind, we can follow the chain of reasoning as below (note that the below has valid Haskell expressions, but isn't straight up compilable in GHC; it is more of a derivation):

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
- If you have access to the value as a monad already, you can simply write: `ma >>= \x -> (f >=> g) x`

## The Laws
## Stacking monads: Monad Transformers
## Applicative and Monad Design Principles
## Applicative and Monadic Architecture???

