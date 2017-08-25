Coming from [part 2](Playing-with-Finite-Volumes-in-dune-gdt,-part-2), we are now in the position to use the capabilities of the local operator and the grid walker. In particular we can visit each intersection only once and reuse the computed numerical flux (due to its conservation principle) to same some computations. Therefore we merely have to add a single line to the `LocalAdvectionFvInnerOperator` (the last one in this snippet):

```cpp
const auto g =
    numerical_flux_(*flux_.local_function(entity), u_inside->vector().get(0), u_outside->vector().get(0), normal);
const auto h = local_range_entity.entity().geometry().volume();
local_range_entity.vector().add(0, (g * intersection.geometry().volume()) / h);
local_range_neighbor.vector().add(0, (-1.0 * g * intersection.geometry().volume()) / h);
```

and tell the grid walker in `AdvectionFvOperator` to apply the operator only once per intersection (the `Primally`):

```cpp
void apply(const DF& source, DF& range, const Dune::XT::Common::Parameter& /*param*/ = {}) const
{
  range.vector() *= 0.;
  LocalizableOperatorBase<GL, DF, DF> walker(grid_layer_, source, range);
  walker.append(local_coupling_operator_, new XT::Grid::ApplyOn::InnerIntersectionsPrimally<GL>());
  walker.append(local_coupling_operator_, new XT::Grid::ApplyOn::PeriodicIntersectionsPrimally<GL>());
  walker.walk();
}
```

We thus already benefit from using the grid walker (apart from other benefits like multithreading support, which was not enabled here): running the test with this operator takes 33s, so we beat the ad-hoc implementation. More in [part 4](Playing-with-Finite-Volumes-in-dune-gdt,-part-4).