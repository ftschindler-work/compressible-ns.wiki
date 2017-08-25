To summarize the previous parts. We've had:

* [variant 1](Playing-with-Finite-Volumes-in-dune-gdt,-part-1): an ad-hoc Finite Volume operator
* [variant 2](Playing-with-Finite-Volumes-in-dune-gdt,-part-2): the same as _variant 1_, but implemented as a dune-gdt operator using the grid walker and a local intersection operator
* [variant 3](Playing-with-Finite-Volumes-in-dune-gdt,-part-3): the same as _variant 2_, but visiting each intersection only once
* [variant 4](Playing-with-Finite-Volumes-in-dune-gdt,-part-4): the same as _variant 1_, but implemented as a dune-gdt operator using the grid walker and a local entity operator (which walks the intersections himself)
* [variant 5](Playing-with-Finite-Volumes-in-dune-gdt,-part-5): the same as in _variant 4_, but allowing for arbitrary zero-order basis (not just those evaluating to 1)
* [variant 6](Playing-with-Finite-Volumes-in-dune-gdt,-part-6): the same as _variant 5_, but using quadratures to allow for arbitrary order bases
* [variant 7](Playing-with-Finite-Volumes-in-dune-gdt,-part-7): the same as _variant 6_, but allowing for arbitrary bases (more than 1 basis function)
* [variant 8](Playing-with-Finite-Volumes-in-dune-gdt,-part-8): the same as _variant 7_, but computing the volume integral
* [variant 9a](Playing-with-Finite-Volumes-in-dune-gdt,-part-9): the same as _variant 8_, but using a P0 DG space
* [variant 9b](Playing-with-Finite-Volumes-in-dune-gdt,-part-9): the same as _variant 8_, but using a P1 DG space

The runtimes for the small grid (4096 entities) are:

Variant |  #DoFs | runtime
------- | ------ | --------
1       |   4096 |   00:38
2       |   4096 |   00:49
3       |   4096 |   00:33
4       |   4096 |   00:33
5       |   4096 | **00:39**
6       |   4096 |   00:45
7       |   4096 |   02:04
8       |   4096 |   02:08
9a      |   4096 | **02:22**
9b      |  12288 |   03:17

## conclusion

* Comparing the first four variants, we can deduce that we do not obtain a performance penalty when complying to the dune-gdt interfaces (3-4), as opposed to the ad-hoc implementation (1): by using the grid walker, we even gain additional benefits (like multithreading, which we did not enable here).
* Since the entity operator based variants (4-5) may behave better in thread parallel runs than the intersection based ones (2-3), I would prefer those.
* Comparing the pure Finite Volume dune-gdt variants (2-5), the most general one (5) performs worse than the best ones accessing the DoF vector directly (3-4).
* Comparing the general DG operator (9a) to the general FV operator (5) clearly shows the impact of quadratures and loops. On the other hand, the DG operator can be used for higher orders, and thus pay off in other szenarios...

## a larger grid

I also compared some of those variants I was interested in on a larger grid (65536 entities). Since the runtimes were much longer, I was not as careful when measuring these results:

Variant |  #DoFs | runtime
------- | ------ | --------
1       |  65536 |   10:09
4       |  65536 |    9:05
5       |  65536 |   11:53
9a      |  65536 |   32:45