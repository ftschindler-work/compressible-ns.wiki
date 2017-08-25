Coming from [part 1](Playing-with-Finite-Volumes-in-dune-gdt,-part-1), the first thing to do is to turn this ad-hoc implementation into a proper dune-gdt operator. Leaving out the boring details (hence the `...`), I implemented the following `AdvectionFvOperator`

```cpp
template <class DF, class GL = typename DF::SpaceType::GridLayerType>
class AdvectionFvOperator : public OperatorInterface<internal::AdvectionFvOperatorTraits<DF, GL>>
{
...
public:
...
  AdvectionFvOperator(const GL& grid_layer,
                      const FluxType& flux,
                      NumericalCouplingFluxType numerical_coupling_flux)
    : grid_layer_(grid_layer)
    , local_coupling_operator_(flux, numerical_coupling_flux)
  {
  }

  void apply(const DF& source, DF& range, const Dune::XT::Common::Parameter& /*param*/ = {}) const
  {
    range.vector() *= 0.;
    LocalizableOperatorBase<GL, DF, DF> walker(grid_layer_, source, range);
    walker.append(local_coupling_operator_, new XT::Grid::ApplyOn::InnerIntersections<GL>());
    walker.append(local_coupling_operator_, new XT::Grid::ApplyOn::PeriodicIntersections<GL>());
    walker.walk();
  }

...

private:
  const LocalAdvectionFvInnerOperator<SpaceType> local_coupling_operator_;
};
```

As you can see, we simply instantiate a `LocalizableOperatorBase` (which is in particular a [grid walker from dune-xt-grid](https://github.com/dune-community/dune-xt-grid/blob/master/dune/xt/grid/walker.hh)) and add the local operator to be applied on every inner and periodic intersection. This only makes sense since we use the periodic grid view, otherwise we would need to treat other boundary types as well. In the `main` we use this operator by changing (note that the numerical flux is not hardcoded any more):

```cpp
//  using OpType = FvOperator<GL, S, V>;
//  OpType advec_op(space, burgers);
using OpType = GDT::AdvectionFvOperator<DF>;
auto upwinding = [](const auto& f, const auto& u, const auto& v, const auto& n) {
  const auto df = f.partial_u({}, (u + v) / 2.);
  if ((df[0] * n) > 0)
    return f.evaluate({}, u) * n;
  else
    return f.evaluate({}, v) * n;
};
OpType advec_op(periodic_leaf_layer, burgers, upwinding);
```

The interesting stuff then happens in the local operator:

```cpp
template <class SpaceType>
class LocalAdvectionFvInnerOperator
    : public LocalCouplingOperatorInterface<internal::LocalAdvectionFvInnerOperatorTraits<SpaceType>>
{
...
public:
...

  LocalAdvectionFvInnerOperator(const FluxType& flux, NumericalFluxType numerical_flux)
    : flux_(flux)
    , numerical_flux_(numerical_flux)
  {
  }

  template <class VectorType, class I>
  void apply(const ConstDiscreteFunction<SpaceType, VectorType>& source,
             const I& intersection,
             LocalDiscreteFunction<SpaceType, VectorType>& local_range_entity,
             LocalDiscreteFunction<SpaceType, VectorType>& local_range_neighbor) const
  {
    const auto& entity = local_range_entity.entity();
    const auto& neighbor = local_range_neighbor.entity();
    const auto normal = intersection.centerUnitOuterNormal();
    const auto u_inside = source.local_discrete_function(entity);
    const auto u_outside = source.local_discrete_function(neighbor);
    const auto g =
        numerical_flux_(*flux_.local_function(entity), u_inside->vector().get(0), u_outside->vector().get(0), normal);
    const auto h = local_range_entity.entity().geometry().volume();
    local_range_entity.vector().add(0, (g * intersection.geometry().volume()) / h);
  }

private:
  const FluxType& flux_;
  const NumericalFluxType numerical_flux_;
};
```

I removed all checks so you can see that we really to the same here as in the ad-hoc implementation from [part 1](Playing-with-Finite-Volumes-in-dune-gdt,-part-1). However, this operator is now implemented as a local coupling operator, acting on intersections. The logic to iterate over the intersections is now hidden in the grid walker, and quite some additional function calls are involved.

Running the test with this operator takes 49s. So we loose quite a bit compared to the ad-hoc implementation, but we may profit from the local operator, see [part 3](Playing-with-Finite-Volumes-in-dune-gdt,-part-3).