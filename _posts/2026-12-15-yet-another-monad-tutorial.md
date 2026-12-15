---
title: "Yet another Monad tutorial"
author: avishek
usemathjax: true
mermaid: false
tags: ["Monads", "Applicatives", "Functional Programming", "Racket", "Haskell"]
draft: false
---

- Boxes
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
        - Right hand side state transformer is dynamically determined
