---
title: "Free and Freer Monads"
author: avishek
usemathjax: true
mermaid: false
tags: ["Monads", "Functional Programming", "Haskell"]
draft: true
published: false
---

_In this post, we discuss Free and Freer monads in Haskell, which are tools for both declaratively composing workflows as well as flexible dependency injection._

## Stacking monads: Monad Transformers
## Applicative and Monad Design Principles
## Applicative and Monadic Architecture???

```racket
(define node-pure
  (λ(tag) (λ(data) (cons tag (cons data '()))))
)

(define terminal
  (λ(balance)
    ((node-pure 'pure) balance)
  )
)

(define withdraw
  (λ(amt)
    (λ(next)
      ((node-pure 'withdraw) (cons amt (cons next '())))
    )
  )
)

(define deposit
  (λ(amt)
    (λ(next)
      ((node-pure 'deposit) (cons amt (cons next '())))
    )
  )
)

(define withdraw-default
  (λ(amt)
    ((withdraw amt) (terminal 'dummy))
  )
)

(define deposit-default
  (λ(amt)
    ((deposit amt) (terminal 'dummy))
  )
)

(define do-with-balance
  (λ(decide-step)
    ((node-pure 'do-with-balance) decide-step)
  )
)

(define do-with-balance-default
  (do-with-balance terminal)
)

(define compose-monad
  (λ(k)
    (λ(head)
      (let ((tag (car head))
            (data (car (cdr head)))
           )
        (cond
          ((eq? tag 'pure) (k data))
          ((eq? tag 'withdraw) ((withdraw (car data)) ((compose-monad k) (car (cdr data)))))
          ((eq? tag 'deposit) ((deposit (car data)) ((compose-monad k) (car (cdr data)))))
          (else ((node-pure 'do-with-balance) (λ(balance) ((compose-monad k) (data balance)))))
        )
      )
    )
  )
)

(define compose-step
  (λ(lhs-step rhs-step)
    ((compose-monad (λ(balance) rhs-step)) lhs-step)
  )
)

(define interpret
  (λ(head balance)
    (let ((tag (car head))
          (data (car (cdr head)))
         )
            (cond
              ((eq? tag 'withdraw) (interpret (car (cdr data)) (- balance (car data))))
              ((eq? tag 'deposit) (interpret (car (cdr data)) (+ balance (car data))))
              ((eq? tag 'do-with-balance) (interpret (data balance) balance))
              (else (cons data balance))
            )
    )
  )
)
```
