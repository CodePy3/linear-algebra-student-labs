# Lab 05 Exercise 1: Explanation

Submit this file (or a `.txt` version) alongside your code, filled in with your own explanation.

Explain how floating-point rounding errors affect the orthogonality of the computed basis vectors and identify which of the three error measures captures this effect most clearly.


as `eps` approaches 0 the two vectors a(1) and a(2) become closer to being parallel, therefore this line of subtraction we break a tip we see in 2.6
of the lecture notes *avoid taking the difference of two very similar terms*.

```
    u -= R[i, j] * Q[:, i]
```

creates a very small value of u that is very close to 0 and has floating point rounding error, therefore when u is normalised:

```
    Q[:, j] = u / R[j, j]
```

this rounding error is amplified due to u's value being stretched when we divide by ||u||.

this rounding error can be seen most clearly in the table in error 2 as that measures whether Q is orthogonal which is a key part of the QR algorithm working,
and Q is made from normalising u, therefore since u is off so is Q, this is why we see errors in the error2 column.

whereas the error 1 column checks if A is equal to QR, the error isn't realised as R comes from Q.
and error 3 checks if R is upper triangular, and the error remains 0 due to the way R is built from 0.

in the extreme case when `eps` = 1e-16 we can see the error go as high as 1.41






