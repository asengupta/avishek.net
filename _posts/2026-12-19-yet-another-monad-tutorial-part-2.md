---
title: "Yet another Monad tutorial: Part Two"
author: avishek
usemathjax: true
mermaid: false
tags: ["Monads", "Applicatives", "Functional Programming", "Kleisli composition", "Haskell"]
draft: false
---

_In this post, we dive deeper into examples of applicatives and monads, including the State monad, which is the basis for several useful constructions. Next, we will see how to compose monads using Monad Transformers, because we might want to use properties of multiple monads on the same data. Finally, we'll look at Kleisli composition (the fish operator `>=>`) as an alternative notation to create argument-free monad constructions._

Note: I will only use Haskell for this article.

* TOC
{:toc}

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

## When the Box is a Function

We have looked at boxes which are static containers of data. We can extend the concept to functions as boxes. The data they contain is their output, given an input. A useful box of this type (as we will see in the State monad) is a function that takes in an `S` and returns a pair `(a, S')`. `S` stands for "State". Thus, this box takes a state of type `s`, and returns two things: a new state of the same type `s` and a result of type `a`. In this case, the core computational type that they contain is `a`, not `s`. We can write it out as:

```haskell
type ST s a = s -> (a, s)
\s -> (valueFn s, stateFn s)
```

The above expresses that both the value and the new state _can_ depend upon the input state. So, both the following two lambdas are examples of State Transformers.

```haskell
st1::ST Int Int
st1 = \n -> (n, n+1)

st2::ST Int [String]
st2 = \n -> (["blah"], n+5)
```

The state transformer (shortened to **ST** from here on out) can compute a new state, but doesn't need to. This is the `pure` for ST:

```haskell
pure x = \s -> (x, s)
```

This ends up being a data holder for `x`, so that, when given any state `s`, emits the value `x` and the exact same state `s` unchanged.

```text
                   ┌─────────────────────────┐
                   │                         │
                   │                         │───────────▶ Value
                   │                         │
  State ──────────▶│    State Transformer    │
                   │                         │
                   │                         │───────────▶ State'
                   │                         │
                   └─────────────────────────┘
```
{: .diagram}
 
This point needs to be stressed: the function is the box, not the pair, and the enclosed computational type is `a` (`Int` and `[String]` in the above examples), not the state type. The `ST s a` notation emphasises this.

## Decorating a State Transformer (Functor)

```haskell
fmapST g st = \s -> let (stv, sts) = st s
                    in (g stv, sts)
```

```text                                                                                               
                                                                                                        
                           (fmapST g st) / (g <$> st)   
          ┌─────────────────────────────────────────────────────────┐                     
          │                                                         │                     
          │                                          ┌─────────┐    │                     
          │                                          │ Combine │    │                     
          │            g  ──────────────────────────▶│         │    │                     
          │                                          │  g stv  │────│───────▶ Out Value   
          │                                          │         │    │          (g stv)    
          │                                    ┌────▶│         │    │                     
          │                                    │     └─────────┘    │                     
          │                                    │                    │                     
          │             ┌──────────────┐       │                    │                     
          │             │              │───────┘                    │                     
          │             │     State    │ ST Value (stv)             │                     
State ────│────────────▶│  Transformer │                            │                     
          │             │              │                            │                     
          │             │              │────────────────────────────│───────▶ Out State   
          │             └──────────────┘                            │          (sts)      
          │                                                         │                     
          │                                                         │                     
          └─────────────────────────────────────────────────────────┘                     
                                                                                     
 ```                                                                                                    
{: .diagram}


## State Applicative: Applicatively combining two State Transformers

Combining two state transformers will seem very similar to function composition: keep passing output state from the LHS ST to the RHS ST. There is one wrinkle though: each ST produces a pair which contains the "value" and the "new state". We already know what to do with the new state (pass it to the next ST). What to do with the LHS ST's value, and the RHS ST's value?

```text
             ┌───────────────────────┐
             │                       │                                                            
             │                       │──────────────────────────────────────────────────────▶ ST-1 Value
             │                       │                                           (What to do with this??)
  State ────▶│  State Transformer 1  │
             │                       │  ST-1 State'
             │                       │───────────┐   
             │                       │           │
             └───────────────────────┘           │
                                                 │
                                                 │      ┌───────────────────────┐                   
                                                 │      │                       │                   
                                                 │      │                       │───────────▶ ST-2 Value
                                                 │      │                       │(What to do with this??)                 
                                                 └─────▶│  State Transformer 2  │                   
                                                        │                       │                   
                                                        │                       │───────────▶ ST-2 State'
                                                        │                       │                   
                                                        └───────────────────────┘                   


```
{: .diagram}
 
Let's think about this for a minute. Our aim is to create a new, composite state transformer which has the same interface, i.e., one state input, an output pair consisting of `(value, outputState)`. We have already piped the output state of "State Transformer 1" to "State Transformer 2". How do we combine the values of ST-1 and ST-2?

As it turns out, there are multiple ways in which we could do it:

- If both values are static data of the same type, we could combine them in some way that is reasonable for their data types, eg: `++` for lists, or some arithmetic operation for numbers. Then, it is a **State Monoid**, instead of a State Applicative.
- If the two values are static data of different types, there may still be some logical way of combining them, One intuitive way to do that is when the LHS value is a function. In that case we can apply the LHS `f` to RHS `x` to get `f x` as the value of the composite state transformer. The diagram below shows this idea. Since function application is the canonical requirement for the type to be an applicative in Haskell, this is the **State Applicative** type.

Note that in the mathematical version, `fmap`'s input function makes the decision on how to combine two values; function application is only one of the options. Haskell picks function application, but generalises it to all possible ways of combining with the following idea:

- Suppose you have `Just 2` and `Just 3`. Instead of forcing yourself to create the LHS as a boxed function in one go (`Just (+ 2)`), you can prepend `fmap` to get what you want, eg:

```haskell
(+) <$> Just 2 <*> Just 3
(*) <$> Just 2 <*> Just 3
```

The general pattern is that you combine boxes, and the values get combined in a specific way; you can specify that extra combination as an independent function, using `liftA2`.

 ```text

                    New State Transformer (composed from ST-1 and ST-2)            
         ┌─────────────────────────────────────────────────────────────────────────┐
         │                                         (fmapST f ST-2)                 │
         │                            +........................................+   │
         │   ┌─────────┐              :                           ┌─────────┐  :   │
         │   │         │              :  ST-1 Value (f)           │ Combine │  :   │          
         │   │         │──────────────:──────────────────────────▶│         │  :   │
  State ─│──▶│  ST-1   │              :                           │  (f x)  │──────│───────▶ New Value
         │   │         │  ST-1 State' :                           │         │  :   │  
         │   │         │───────────┐  :                     ┌────▶│         │  :   │
         │   └─────────┘           │  :                     │     └─────────┘  :   │
         │                         │  :                     │                  :   │
         │                         │  :   ┌─────────┐       │                  :   │ 
         │                         │  :   │         │───────┘                  :   │
         │                         │  :   │         │ ST-2 Value (x)           :   │
         │                         └─────▶│  ST-2   │                          :   │
         │                            :   │         │                          :   │
         │                            :   │         │──────────────────────────────│───────▶ ST-2 State'
         │                            :   └─────────┘                          :   │
         │                            +........................................+   │
         │                                                                         │
         └─────────────────────────────────────────────────────────────────────────┘

```
{: .diagram}

```haskell
stf <*> stx = \s -> let (stfVal, stfSt) = (stf s)
                        (stxVal, stxSt) = (stx stfSt) in
                            (stfVal stxVal, stxSt)
```

Note that the `stx` is being treated just like a functor, so we can alternatively write:

```haskell
stf <*> stx = \s -> let (stfVal, stfSt) = (stf s) in
                            (fmapST stfVal stx) stfSt
```

Here is some example code you can run to see it in action. For this composition, let's invent an operator `|*|`, since the actual `<*>` requires us to build instances of the `Applicative` type, and I want to show a simplified example without the type machinery.

```haskell
infixl 4 |*|

stf |*| stx = \s -> let (f, sf) = stf s
                        (x, sx) = stx sf
                    in (f x, sx)
```
You can try this with:

```shell
ghci> st1 = \s -> (\x -> x * 2, s ++ ["st1-additional-state"])
ghci> st2 = \s -> (1, s ++ ["st2-additional-state"])
ghci> (st1 |*| st2) ["initial-state"]

(2,["initial-state","st1-additional-state","st2-additional-state"])

```

## State Monad: Monadically combining two State Transformers

The situation is a little different for monads, in terms of how the value of the first ST is used. Remember that in applicatives that the LHS contains a function that needs to be applied to the boxed RHS argument. The order is reversed in monads - this part is unremarkable - but the boxed function is no longer supplied directly, it is given by another bare function that uses the value of the first ST to decide what the boxed function should be. The dynamically generated boxed function then takes the state of the first box (ST in this case) to generate the value and state of the composite box (ST).
In Haskell, it looks something like the following:

```haskell
stx >>= f = \s -> let (stxValue, stxState) = stx s in
                    (f stxValue) stxState
```
 
For a state transformer, monadic composition looks like the following picture.

```text

                    New State Transformer (composed from ST-1 and ST-2)            
         ┌────────────────────────────────────────────────────────────────────────┐
         │                                                                        │
         │                            ┌─────┐                                     │
         │  f ───────────────────────▶│     │                                     │
         │                            │     │                                     │
         │   ┌─────────┐              │  $  │─────────────────▶ (f st1Value)      │
         │   │         │  st1Value    │     │                   ┌─────────┐       │          
         │   │         │─────────────▶│     │                   │         │───────│───────▶ New Value
  State ─│──▶│  ST-1   │              └─────┘                   │         │       │
         │   │         │  st1State                              │  ST-2   │       │  
         │   │         │───────────────────────────────────────▶│         │───────│───────▶ ST-2 State'
         │   └─────────┘                                        │         │       │
         │                                                      └─────────┘       │
         │                                                                        │ 
         │                                                                        │
         │                                                                        │
         └────────────────────────────────────────────────────────────────────────┘

```
{: .diagram}

These are the primary differences between the applicative `apply` and monad `bind` operators; only the last two points are specific to the state pattern.

- The order of the function and the argument (function -> argument in applicative `apply`, argument -> function in monadic `bind`)
- The actual function to apply on the argument is directly given in the applicative case, and is decided by another function in the monadic case.
- For the state applicative, the value of the LHS applicative is a function applied to the value of the RHS applicative, to get the final value.
- For the state monad, the value of the LHS monad is used by the RHS function to decide which RHS monad to chain to the LHS monad.

## Example: State Monoid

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

## Applicative variations on a theme

```haskell
infixl 4 |^|
pureAcc bal = \amt -> ([], bal + amt)
deposit amt = \delta -> ((++ ["Deposited"]), delta + amt)
withdraw amt = \delta -> ((++ ["Withdrew"]), delta - amt)

stf |^| stx = \s -> let (f, sf) = stf s
                        (x, sx) = stx sf
                    in (f x, sx)
```
Run the above like:

```haskell
(withdraw 200 |^| (withdraw 700 |^| (deposit 300 |^| pureAcc 1000))) 0
```

```haskell
infixl 4 |^|
infixl 4 |%|
loggable accST = \bal -> let (log, balance) = (accST bal) in
                            ((log ++), balance)
pureAcc = \bal -> ([], bal)
deposit amt = \bal -> (["Deposited"], bal + amt)
withdraw amt = \bal -> (["Withdrew"], bal - amt)

stf |^| stx = \s -> let (f, sf) = stf s
                        (x, sx) = stx sf
                    in (f x, sx)
stf |%| stx = loggable stf |^| stx
-- Note: loggable is just fmap on accST, so you could write:
stf |%| stx = fmapST (++) stf |^| stx
```

Note that `loggable` is just `fmap` on `accST`, so you could write:

```haskell
stf |%| stx = fmapST (++) stf |^| stx
```

The above starts with the data and pairwise builds up and materialises the log, and wraps it in a partial `++` in preparation for the next element in the chain. Run the above with:

```haskell
(pureAcc |%| deposit 200 |%| withdraw 30 |%| deposit 3000) 100
```

Note that this gets us to an unlimited applicative chain, with good ergonomics, thanks to the sugar provided by the `|%|` operator. This also proves that the applicative pattern is not just for applying conventional wrapped functions to wrapped arguments; the leftmost term, even if it is data, can always be turned into a function by `fmap`ping a binary function onto it. The rest of it is ergonomics; the `|%|` operator is there to prevent having to explictly wrap every LHS term in an `fmap` invocation.

```haskell
infixr 4 |^|
pureAcc = \bal -> ([], bal)
deposit amt = \bal -> ((["Deposited"] ++), bal + amt)
withdraw amt = \bal -> ((["Withdrew"] ++), bal - amt)

stf |^| stx = \s -> let (f, sf) = stf s
                        (x, sx) = stx sf
                    in (f x, sx)
```

The above starts with the operations, adding logs like `["A"] ++ (["B] ++ (["C"] ++ ... ++ (["Z"] ++ [])))`. The last `pureAcc` is a dummy which simply returns `[]` to terminate the log append chain.
The important thing to know is the `infixr` expression instead of `infixl`, like in the other code so far. This changes the direction of grouping, so when you write the following:

```haskell
(deposit 200 |^| deposit 300 |^| withdraw 500 |^| pureAcc) 2000
```

the grouping, which dictates the order of evaluation is this:

```haskell
(deposit 200 |^| (deposit 300 |^| (withdraw 500 |^| pureAcc)))
```

```haskell
infixl 4 |@|
pureAcc bal = \log -> (bal, log)
deposit amt = \log -> (\bal -> bal + amt, ["Deposited"] ++ log)
withdraw amt = \log -> (\bal -> bal - amt, ["Withdrew"] ++ log)

stf |@| stx = \s -> let (f, sf) = stf s
                        (x, sx) = stx sf
                    in (f x, sx)
```
You can run the above with:

```haskell
(withdraw 200 |@| (withdraw 700 |@| (deposit 300 |@| pureAcc 1000))) []
```

## Example: Finite State Applicatives

This is an example of how to do validation while logging errors, and not stopping till all validations have run. The difference between this and Haskell's standard `Validation` is that this one uses a State Transformer for kicks, while Haskell's uses a simple sum type for the applicative type.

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
## Example: Infinite State Applicatives using recursive definitions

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

