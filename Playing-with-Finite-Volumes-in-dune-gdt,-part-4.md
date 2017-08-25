Coming from [part 3](Playing-with-Finite-Volumes-in-dune-gdt,-part-3), I would like to make the operator a bit more general: it currently presumes that the local basis evalautes to 1 (which allows us to just use the entries of the DoF vectors). However, a different kind of discrete function space (say a zero order discontinuous Galerkin) might have a single constant basis function with a different value: in general, we need to evaluate the local functions (instead of taking the DoF entries) and we need to devide by the local mass matrix of the basis (not simple the volume of the entity, `h`).

The latter requires that we implement the operator as a volume operator (acting on entities) as opposed to a coupling operator (acting on intersections): we need to consider the integrals on all intersections and then divide by a volume integral we compute on the entity. Since we are going into the direction of a DG operator here, I started to implement

```cpp
template <class DF, class GL = typename DF::SpaceType::GridLayerType>
class AdvectionDgOperator : public OperatorInterface<internal::AdvectionDgOperatorTraits<DF, GL>>
{
...
public:
...
  AdvectionDgOperator(const GL& grid_layer,
                      const FluxType& flux,
                      NumericalCouplingFluxType numerical_coupling_flux)
    : grid_layer_(grid_layer)
    , local_operator_(grid_layer_, flux, numerical_coupling_flux)
  {
  }

  void apply(const DF& source, DF& range, const XT::Common::Parameter& /*param*/ = {}) const
  {
    range.vector() *= 0.;
    LocalizableOperatorBase<GL, DF, DF> walker(grid_layer_, source, range);
    walker.append(local_operator_);
    walker.walk();
  }
...
private:
...
  const LocalAdvectionDgOperator<SpaceType, GL> local_operator_;
};
```

used it in the `main` by

```cpp
//  using OpType = GDT::AdvectionFvOperator<DF>;
using OpType = GDT::AdvectionDgOperator<DF>;
```

and implemented the corresponding local operator

```cpp
template <class SpaceType, class GridLayerType = typename SpaceType::GridLayerType>
class LocalAdvectionDgOperator
    : public LocalOperatorInterface<internal::LocalAdvectionDgOperatorTraits<SpaceType, GridLayerType>>
{
...
public:
...

  LocalAdvectionDgOperator(const GridLayerType& grid_layer, const FluxType& flux, NumericalFluxType numerical_flux)
    : grid_layer_(grid_layer)
    , flux_(flux)
    , numerical_flux_(numerical_flux)
  {
  }

  template <class VectorType>
  void apply(const ConstDiscreteFunction<SpaceType, VectorType>& source,
             LocalDiscreteFunction<SpaceType, VectorType>& local_range) const
  {

    const auto& entity = local_range.entity();
    const auto h = entity.geometry().volume();
    const auto u_inside = source.local_discrete_function(entity);
    for (auto&& intersection : Dune::intersections(s_.grid_layer(), entity)) {
      const auto neighbor = intersection.outside();
      const auto normal = intersection.centerUnitOuterNormal();
      const auto u_outside = source.local_discrete_function(neighbor);
      const auto g = numerical_flux_(
          *flux_.local_function(entity), u_inside->vector().get(0), u_outside->vector().get(0), normal);
      local_range.vector().add(0, (g * intersection.geometry().volume()) / h);
    }
  }

private:
  const GridLayerType& grid_layer_;
  const FluxType& flux_;
  const NumericalFluxType numerical_flux_;
};
```

This is now exactly the same as the ad-hoc implementation from the beginning, but wrapped into a dune-gdt operator. Runnin the example took 33s (don't ask me why). More in [part 5](Playing-with-Finite-Volumes-in-dune-gdt,-part-5).