---
title: "Yet another Monad tutorial: Part Two"
author: avishek
usemathjax: true
mermaid: false
tags: ["Monads", "Applicatives", "Functional Programming", "Haskell"]
draft: false
---

_In this post, we dive deeper into examples of applicatives and monads, including the State monad, which is the basis for several useful constructions. Next, we will see how to compose monads using Monad Transformers, because we might want to use properties of multiple monads on the same data. Finally, we'll look at Kleisli composition (the fish operator `>=>`) as an alternative notation to create argument-free monad constructions._

Note: I will only use Haskell for this article.

* TOC
{:toc}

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

