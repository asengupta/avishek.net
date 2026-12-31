---
title: "Yet another Monad tutorial: Part Two"
author: avishek
usemathjax: true
mermaid: false
tags: ["Monads", "Applicatives", "Functional Programming", "Haskell"]
draft: false
---

_In this post, we dive deeper into applicatives and monads through the State Transformer, where the box is no longer a static container, but a function from a state to a value and a new state. We will build up its functor, applicative, and monad versions from scratch. Then, we'll work through a running bank balance example in four variations, each wiring the same applicative chain differently: what the state carries, what the value carries, and how operator associativity groups the chain all affect what each step can and cannot do. Finally, we will use a State Applicative to run a set of validations which accumulate errors in a log, instead of stopping at the first failure._

- [Part One: Functors, Applicatives, and Monads in Lisp]({% post_url 2026-12-15-yet-another-monad-tutorial-part-1 %})
- [Part Two: State Transformers (this one)]({% post_url 2026-12-19-yet-another-monad-tutorial-part-2 %})
- [Part Three: Recursion, Laws, and Kleisli Composition]({% post_url 2026-12-19-yet-another-monad-tutorial-part-3 %})

This is the second part of a series. [Part 1]({% post_url 2026-12-15-yet-another-monad-tutorial-part-1 %}) built up an intuition for functors, applicatives, and monads using elementary Lisp syntax; here, we put those ideas to work on state transformers.

**Note: I will use only Haskell for this article.**

**Note: I have deliberately named all bound arguments in the interests of clarity and explicitness.**

**Note: I have deliberately not built instances of the standard Functor, Applicative, and Monad typeclasses in this post to cut out some of the clutter, and force ourselves to write things from scratch.**

* TOC
{:toc}

## State Transformer: When the Box is a Function

We have looked at boxes which are static containers of data. We can extend the concept to functions as boxes. The data they contain is their output, given an input. A useful box of this type (as we will see in the State monad) is a function that takes in an `s` and returns a pair `(a, s')`. `s` stands for "State". Thus, this box takes a state of type `s`, and returns two things: a new state of the same type `s` and a result of type `a`. In this case, the core computational type that they contain is `a`, not `s`. We can write it out as:

```haskell
type ST s a = s -> (a, s)
```

This is called a **State Transformer**. Any state transformer then has the following shape, where `valueFn` and `stateFn` are placeholders for whatever arbitrary logic computes the value and the new state:

```haskell
\s -> (valueFn s, stateFn s)
```

The above expresses that both the value and the new state _can_ depend upon the input state. So, both the following two lambdas are examples of state transformers.

```haskell
st1::ST Int Int
st1 = \n -> (n, n+1)

st2::ST Int [String]
st2 = \n -> (["blah"], n+5)
```

The state transformer (shortened to **ST** from here on out) can compute a new state, _but doesn't need to_. This is the `pure` for ST:

```haskell
pure x = \s -> (x, s)
```

This ends up being a data holder for `x` which, when given any state `s`, emits the value `x` and the exact same state `s` unchanged.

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
 
This point needs to be stressed: **the function is the box, not the pair**, and the enclosed computational type is `a` (`Int` and `[String]` in the above examples), not the state type. The `ST s a` notation emphasises this. The state type for all STs that will be wired together is necessarily fixed to be the same; the computational type `a` may freely vary from ST to ST.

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

**Combining two state transformers will seem very similar to function composition**: keep passing output state from the LHS ST to the RHS ST. There is one wrinkle though: each ST produces a pair which contains the "value" and the "new state". We already know what to do with the new state (pass it to the next ST). **What to do with the LHS ST's value, and the RHS ST's value?**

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
- If the two values are static data of different types, there may still be some logical way of combining them. One intuitive way to do that is when the LHS value is a function. In that case we can apply the LHS `f` to RHS `x` to get `f x` as the value of the composite state transformer. The diagram below shows this idea. Since function application is the canonical requirement for the type to be an applicative in Haskell, this is the **State Applicative** type.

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

The situation is a little different for monads, in terms of how the value of the first ST is used. Remember that in applicatives, the LHS contains a function that needs to be applied to the boxed RHS argument. The order is reversed in monads - this part is unremarkable - but the boxed function is no longer supplied directly, it is given by another bare function that uses the value of the first ST to decide what the boxed function should be. The dynamically generated boxed function then takes the state of the first box (ST in this case) to generate the value and state of the composite box (ST).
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

## Bank Balance example: Applicative variations on a theme

We will look at a few ways to write an applicative chain based on the above definition of applicative composition of state transformers. This will also give us the opportunity to look at potentially multiple representations of the domain, and how different ways of putting these blocks together can affect what we can or cannot do.

For our example, we will exercise a toy bank account, which we can only deposit to or withdraw from. Every operation adds a log entry. The bank balance and the deposit / withdrawal amounts will be represented as simple numbers. For design purposes, we will represent each operation (deposit / withdrawal) as a state transformer. Each version will make a choice about what the value and state channels carry.

### Version 1: Accumulating deltas

```haskell
infixl 4 |^|
pureAcc bal = \delta -> ([], bal + delta)
deposit amt = \delta -> ((["Deposited"] ++), delta + amt)
withdraw amt = \delta -> ((["Withdrew"] ++), delta - amt)

stf |^| stx = \s -> let (f, sf) = stf s
                        (x, sx) = stx sf
                    in (f x, sx)
```
Run the above like:

```haskell
(withdraw 200 |^| (withdraw 700 |^| (deposit 300 |^| pureAcc 1000))) 0
```

The wiring for the above looks like this:

```text
                                                                                                              ┌─────┐
                    ┌────────────────────────────────────────────────────────────────────────────────────────▶│ f x │─────▶ ["Withdrew","Withdrew","Deposited"] (Out Value)
                    │                                                                                         └─────┘
                    │                                                                                            ▲
                    │                                                                                            │ ["Withdrew","Deposited"]
                    │                                                                                         ┌─────┐
                    │                              ┌─────────────────────────────────────────────────────────▶│ f x │
                    │                              │                                                          └─────┘
                    │                              │                                                             ▲
                    │                              │                                                             │ ["Deposited"]
                    │                              │                                                          ┌─────┐
                    │                              │                              ┌──────────────────────────▶│ f x │
                    │                              │                              │                           └─────┘
                    │                              │                              │                              ▲
                    │                              │                              │                              │
                    │ (["Withdrew"] ++)            │ (["Withdrew"] ++)            │ (["Deposited"] ++)           │ []
    ┌─────────────┐ │              ┌─────────────┐ │              ┌─────────────┐ │              ┌─────────────┐ │
    │withdraw 200 │─┘              │withdraw 700 │─┘              │ deposit 300 │─┘              │pureAcc 1000 │─┘
    │ delta - 200 │                │ delta - 700 │                │ delta + 300 │                │1000 + delta │
0──▶│             │───────────────▶│             │───────────────▶│             │───────────────▶│             │─────▶ 400 (Out State)
    └─────────────┘  -200          └─────────────┘  -900          └─────────────┘  -600          └─────────────┘
```
{: .diagram}

[![Version 1 wiring, with composite state transformers](/assets/images/monad-tutorial-part-2-version-1-wiring.svg){: style="max-width: 100%; height: auto;"}](/assets/images/monad-tutorial-part-2-version-1-wiring.svg){: target="_blank" title="Click to open full size"}

Characteristics of the above code are:

- The state is the continuously updating delta change (sum total of inflows and outflows) to the bank balance.
- The value of each `withdraw`/`deposit` ST is a function which prepends an entry to the "rest of the log"; practically, this means entries appear in the order in which each step is encountered. The aggregate log of all the transactions run so far, materialises in the final step.
- The initial input to the composite machine is the current delta, which would usually be 0, but it could be non-zero if there have been other delta changes upstream, and this pipeline is part of a bigger chain of balance updates.
- The delta is applied to the actual bank account balance in the last step, where `pureAcc 1000` is the last step.
- None of the update steps are aware of the current running balance of the account, and thus cannot run any logic which depends upon the actual balance of the account, eg: "Do not withdraw if the balance is below a certain threshold". This is a disadvantage.

The `infixl` designator plays an important role. It means that the operator `|^|` is left associative, i.e., when there are no brackets for explicit grouping, the language groups pairs from the left first. So, if I were to write:

```haskell
(withdraw 200 |^| withdraw 700 |^| deposit 300 |^| pureAcc 1000) 0
```

it would group it as:

```haskell
(((withdraw 200 |^| withdraw 700) |^| deposit 300) |^| pureAcc 1000) 0
```

which would be an error in the very first grouping, because the application assumes that the left side of the value is a function (eg, `(["Deposited"] ++)`) and the right side is plain data, like `[]` in the case of `pureAcc 1000`; in this case, the right side is a function `(["Withdrew"] ++)`. Thus, the left associativity forces us to explicitly group our application chain. The order of evaluation is still left-to-right; the infix setting determines which operands a function gets applied on.

If we wanted a version without the explicit grouping, we can switch to right associativity, with `infixr 4 |^|`. It is important to note that the grouping does not change the order in which state flows through the chain: `|^|` always feeds the output state of its LHS ST into its RHS ST, so state always flows left to right. What the grouping does change is how the values are combined. As for when things are actually computed, Haskell uses lazy evaluation, so it only evaluates what is needed, starting from the outermost expression: that is the outermost `|^|`, which first needs its left operand, `withdraw 200`.

### Version 2: Threading running balance through state transformers

Let's modify the above version to not aggregate deltas, but have the state carry the running bank balance. We will also use `infixr` instead of `infixl`.

```haskell
infixr 4 |^|
pureAcc = \bal -> ([], bal)
deposit amt = \bal -> ((["Deposited"] ++), bal + amt)
withdraw amt = \bal -> ((["Withdrew"] ++), bal - amt)

stf |^| stx = \s -> let (f, sf) = stf s
                        (x, sx) = stx sf
                    in (f x, sx)
```

Run the above with the following:

```haskell
(deposit 200 |^| deposit 300 |^| withdraw 500 |^| pureAcc) 2000
```

The wiring for the above looks like this:

```text
                                                                                                                 ┌─────┐
                       ┌────────────────────────────────────────────────────────────────────────────────────────▶│ f x │─────▶ ["Deposited","Deposited","Withdrew"] (Out Value)
                       │                                                                                         └─────┘
                       │                                                                                            ▲
                       │                                                                                            │ ["Deposited","Withdrew"]
                       │                                                                                         ┌─────┐
                       │                              ┌─────────────────────────────────────────────────────────▶│ f x │
                       │                              │                                                          └─────┘
                       │                              │                                                             ▲
                       │                              │                                                             │ ["Withdrew"]
                       │                              │                                                          ┌─────┐
                       │                              │                              ┌──────────────────────────▶│ f x │
                       │                              │                              │                           └─────┘
                       │                              │                              │                              ▲
                       │                              │                              │                              │
                       │ (["Deposited"] ++)           │ (["Deposited"] ++)           │ (["Withdrew"] ++)            │ []
       ┌─────────────┐ │              ┌─────────────┐ │              ┌─────────────┐ │              ┌─────────────┐ │
       │ deposit 200 │─┘              │ deposit 300 │─┘              │withdraw 500 │─┘              │   pureAcc   │─┘
       │  bal + 200  │                │  bal + 300  │                │  bal - 500  │                │     bal     │
2000──▶│             │───────────────▶│             │───────────────▶│             │───────────────▶│             │─────▶ 2000 (Out State)
       └─────────────┘  2200          └─────────────┘  2500          └─────────────┘  2000          └─────────────┘
```
{: .diagram}

[![Version 2 wiring, with composite state transformers](/assets/images/monad-tutorial-part-2-version-2-wiring.svg){: style="max-width: 100%; height: auto;"}](/assets/images/monad-tutorial-part-2-version-2-wiring.svg){: target="_blank" title="Click to open full size"}

Characteristics of this version are:

- The balance is now given as input to the composite state transformer, instead of the delta.
- The balance is now part of the state at each step; each step now has the opportunity to inspect the balance and (potentially) run logic conditional on that balance.
- The order of changes to the balance is from left to right, i.e., the leftmost balance change is applied first.
- The log-prepending functions are carried along in the value channel.
- Like Version 1, each step's log entry is prepended to the log of the rest of the chain, building up `["A"] ++ (["B"] ++ (["C"] ++ ... ++ (["Z"] ++ [])))`; so the entries appear in chain order.
- The last `pureAcc` no longer has the actual balance. It signifies termination of the chain.
    - Like before, it returns `[]` as the value to terminate the log append chain.
    - It returns the balance as was given to it, because it does not perform any balance changes itself.

### Version 3: An operator for ergonomics

We can make a modification to the above to improve the ergonomics of adding to the log. Instead of requiring every step ST to return a log-prepending function, we can let each step just return a plain single-element list containing the log entry they have added. The question then is how to convert the LHS ST's value into a function before applying it to the RHS log list. That is, we have (this is not valid Haskell syntax):

```haskell
LHS = \bal -> (["Deposited"], bal + 200)
RHS = \bal -> ([], bal)
```
and we want to turn LHS into `LHS = \bal -> ((["Deposited"] ++), bal + 200)` without modifying the code directly.

Functors to the rescue. We have already seen `fmapST`:

```haskell
fmapST g st = \s -> let (stv, sts) = st s
                    in (g stv, sts)
```

We can express the desired transformation like so:

```haskell
(fmapST (++) stf) |^| stx
```

Note, if you were using the built-in `Functor` and `Applicative` types, you'd just write `(++) <$> stf <*> stx`.
Anyway, our chain now looks like (formatted for readability):

```haskell
(
    (fmapST (++) (
                    (fmapST (++) (
                                    (fmapST (++) (deposit 200)
                                    ) |^| deposit 300
                                 )
                    ) |^| withdraw 500
                 )
    ) |^| pureAcc
) 2000
```

But this is ugly! Let's define another operator `|%|` as:

```haskell
stf |%| stx = fmapST (++) stf |^| stx
```

Now we can rewrite our chain cleanly again with this new operator:

```haskell
(deposit 200 |%| deposit 300 |%| withdraw 500 |%| pureAcc) 2000
```

The final code then looks like:

```haskell
infixl 4 |^|
infixl 4 |%|

pureAcc = \bal -> ([], bal)
deposit amt = \bal -> (["Deposited"], bal + amt)
withdraw amt = \bal -> (["Withdrew"], bal - amt)

stf |^| stx = \s -> let (f, sf) = stf s
                        (x, sx) = stx sf
                    in (f x, sx)
stf |%| stx = (fmapST (++) stf) |^| stx
```

The wiring for `(deposit 200 |%| deposit 300 |%| withdraw 500 |%| pureAcc) 2000` looks like this. Compare it with Version 2: the state wiring is identical, but the value combinations are mirrored, building up from the left instead of the right. Each combination node first `fmap`s `(++)` onto the value of the composite ST built so far, and then applies the result.

```text
                                                                                                   ┌──────────┐
                                                                                      ┌───────────▶│fmap (++) │─────▶ ["Deposited","Deposited","Withdrew"] (Out Value)
                                                                                      │            │ then f x │
                                                                                      │            └──────────┘
                                                 ["Deposited","Deposited","Withdrew"] │                 ▲
                                                                        ┌──────────┐  │                 │
                                                           ┌───────────▶│fmap (++) │──┘                 │
                                                           │            │ then f x │                    │
                                                           │            └──────────┘                    │
                                 ["Deposited","Deposited"] │                 ▲                          │
                                             ┌──────────┐  │                 │                          │
                       ┌────────────────────▶│fmap (++) │──┘                 │                          │
                       │                     │ then f x │                    │                          │
                       │                     └──────────┘                    │                          │
                       │                          ▲                          │                          │
                       │ ["Deposited"]            │ ["Deposited"]            │ ["Withdrew"]             │ []
       ┌─────────────┐ │          ┌─────────────┐ │          ┌─────────────┐ │          ┌─────────────┐ │
       │ deposit 200 │─┘          │ deposit 300 │─┘          │withdraw 500 │─┘          │   pureAcc   │─┘
       │  bal + 200  │  2200      │  bal + 300  │  2500      │  bal - 500  │  2000      │     bal     │
2000──▶│             │───────────▶│             │───────────▶│             │───────────▶│             │─────▶ 2000 (Out State)
       └─────────────┘            └─────────────┘            └─────────────┘            └─────────────┘
```
{: .diagram}

[![Version 3 wiring, with composite state transformers](/assets/images/monad-tutorial-part-2-version-3-wiring.svg){: style="max-width: 100%; height: auto;"}](/assets/images/monad-tutorial-part-2-version-3-wiring.svg){: target="_blank" title="Click to open full size"}

Note that **we flipped the associativity of the `|^|` back to `infixl` without any ill-effects**; in fact we can give it `infixl` or `infixr`, and either would work. This is because the `infixl` grouping of the `|%|` operator forces the top level associativity. Inside the `|%|` operator, there is only one `|^|` operator, so associativity does not matter. The top level grouping by `|%|` forces piecemeal application of `|^|` so that `infixl` / `infixr` setting of the `|^|` does not matter anymore.

Note that this gets us to an **unbounded applicative chain**, with good ergonomics, thanks to the sugar provided by the `|%|` operator. The above examples also prove that the applicative pattern is not just for applying conventional wrapped functions to wrapped arguments; the leftmost term, even if it is data, can always be turned into a function by `fmap`ping a binary function onto it. The rest of it is ergonomics; the `|%|` operator is there to prevent having to explicitly wrap every LHS term in an `fmap` invocation.

### Version 4: Swapping roles

For the final version, **we will flip the roles of value and state**, i.e., value will now contain the running bank balance, and state will contain the aggregated log.

```haskell
infixr 4 |@|
pureAcc bal = \log -> (bal, log)
deposit amt = \log -> (\bal -> bal + amt, ["Deposited"] ++ log)
withdraw amt = \log -> (\bal -> bal - amt, ["Withdrew"] ++ log)

stf |@| stx = \s -> let (f, sf) = stf s
                        (x, sx) = stx sf
                    in (f x, sx)
```
You can run the above with:

```haskell
(withdraw 200 |@| withdraw 700 |@| deposit 300 |@| pureAcc 1000) []
```

Since `|@|` is declared `infixr`, this groups as `withdraw 200 |@| (withdraw 700 |@| (deposit 300 |@| pureAcc 1000))`, so we do not need the explicit brackets that Version 1 needed.

The wiring for the above looks like this:

```text
                                                                                                               ┌─────┐
                     ┌────────────────────────────────────────────────────────────────────────────────────────▶│ f x │─────▶ 400 (Out Value)
                     │                                                                                         └─────┘
                     │                                                                                            ▲
                     │                                                                                            │ 600
                     │                                                                                         ┌─────┐
                     │                              ┌─────────────────────────────────────────────────────────▶│ f x │
                     │                              │                                                          └─────┘
                     │                              │                                                             ▲
                     │                              │                                                             │ 1300
                     │                              │                                                          ┌─────┐
                     │                              │                              ┌──────────────────────────▶│ f x │
                     │                              │                              │                           └─────┘
                     │                              │                              │                              ▲
                     │                              │                              │                              │
                     │ (-200)                       │ (-700)                       │ (+300)                       │ 1000
     ┌─────────────┐ │              ┌─────────────┐ │              ┌─────────────┐ │              ┌─────────────┐ │
     │withdraw 200 │─┘              │withdraw 700 │─┘              │ deposit 300 │─┘              │pureAcc 1000 │─┘
     │["Withdrew"] │                │["Withdrew"] │                │["Deposited"]│                │             │
[]──▶│   ++ log    │───────────────▶│   ++ log    │───────────────▶│   ++ log    │───────────────▶│     log     │─────▶ ["Deposited",
     └─────────────┘  ["Withdrew"]  └─────────────┘  ["Withdrew",  └─────────────┘  ["Deposited", └─────────────┘        "Withdrew",
                                                      "Withdrew"]                    "Withdrew",                         "Withdrew"]
                                                                                     "Withdrew"]                        (Out State)
```
{: .diagram}

[![Version 4 wiring, with composite state transformers](/assets/images/monad-tutorial-part-2-version-4-wiring.svg){: style="max-width: 100%; height: auto;"}](/assets/images/monad-tutorial-part-2-version-4-wiring.svg){: target="_blank" title="Click to open full size"}

Characteristics of this version are:

- Each step sees the balance after the steps to its right. `withdraw 200` gets the balance after `deposit 300` and `withdraw 700` have been applied (in that order), which is the reverse of the chain order.
- The logs would have been added in reverse order if they were being appended to the previous logs. This is because log appending happens in chain order, but at the time of log appending, the balance update logic hasn't run yet (the balance update function application happens outside the ST). Prepending the log entry makes the order of the log entries match the order of balance updates.
- This design is rather inflexible. Even though this forms an applicative chain, the value channel is used up by the bank balance. In state transformers, the value channel has the flexible type, to allow for different types of results to be returned by the ST. We lose that flexibility here.
- The balance cannot affect the log, because they are not inside the same lambda. In the previous versions, the LHS function's only job is to add log entries, the ST itself runs the operations and decides both the amount to emit and the log entry to emit at the same time.

## Validation with State Applicatives

This is an example of how to do validation while logging errors, and not stopping till all validations have run.
We have a function (here, a `Person` constructor) which takes in a set of heterogeneous arguments (name and age) which need to be validated prior to the constructor being called with all the values (and thus constructing a full `Person` data object). This is function application, and we can take advantage of applicatives to wrap each check in a state transformer, which appends logs on failure, and emits success / failure on its value channel. The `<%>` operator checks the values of the state transformers on both sides and either incrementally invokes the partially-applied constructor with the latest argument, or passes failure along.
The difference between this and the `Validation` type from Haskell's [`validation`](https://hackage.haskell.org/package/validation) package is that this one uses a state transformer for kicks, while Haskell's uses a simple sum type for the applicative type. The other difference is that the Haskell version runs immediately because there is no deferred code to be run, whereas this version does not run until an initial list of log entries has been provided.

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
                | age < 18 = (MyFailure "cannot be less than 18", log ++ ["cannot be less than 18"])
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

o = purePerson Person <%> checkName "Avishek" <%> checkAge 10
```

You can run it like so:

```shell
ghci> o []
(MyFailure "cannot be less than 18",["cannot be less than 18"])
```

To see that the chain keeps going after a failure, make both checks fail:

```shell
ghci> (purePerson Person <%> checkName "" <%> checkAge 10) []
(MyFailure "cannot be less than 18",["name cannot be empty","cannot be less than 18"])
```

Note that the chain does not stop at the first failure; once a failure is reached everything beyond is reported as failure, but all the validations still run. Only the last failure shows up in the value channel, and the log in the state contains all the validation failure messages.

## Conclusion, and Hints for reasoning about evaluation and execution

Take the state transformer; a complete monad chain or an applicative chain is built immediately, but the actual execution only happens when the final composite state transformer is fed an input state. Conversely, if the monad is a static type, the binding of the monads happens at the same time as the semantic evaluation of the monad chain.

Wiring: `infixl`/`infixr` only decides the grouping, meaning which STs are combined with which, and so which value each function ends up applied to.

Regarding evaluation: it's a dependency question, but in Haskell it starts from the demand, not from the input. When you ask for the result, Haskell works backwards to whatever that result depends on. Following those dependencies always leads to the leftmost ST first, because |^| runs stf s before stx: the right side needs the left side's output state. So the data flows forward from the outside input, but only as far as something actually needs it. If you ask only for the final balance, for example, the log functions are never applied at all.
The most rewarding way of understanding how all the wiring works, is to grab a pen and paper, and sketch out the wiring, and then trace how data flows through a given execution, assuming a particular input. It immediately gives you a sense of what fires before, what fires after. Even though I've traced out quite a bit to make the explanations more lucid, nothing beats trying it out yourself; it internalises some of the ideas that mere reading cannot.

