Coming from [part 8](Playing-with-Finite-Volumes-in-dune-gdt,-part-8), we can now plug in a mathematically equivalent P0 DG space instead of the FV one, simply by changin the following two lines in the main:

```cpp
//  auto leaf_layer = grid.leaf_view();
auto leaf_layer = grid.leaf_part();
...
//  using S = FvSpace<GL, R, r>;
using S = DuneFemDgSpaceWrapper<GL, 0, R, r>;
```

Using this DG space, running the test takes 2m22s. Using a P1 DG space takes 3ms17.

The summary in [part 10](Playing-with-Finite-Volumes-in-dune-gdt,-part-10).