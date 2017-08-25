Coming from [part 4](Playing-with-Finite-Volumes-in-dune-gdt,-part-4), the next step is now to evaluate the basis and the local functions, instead of taking the DoF entries directly. This will allow us to use arbitrary discrete function spaces of polynomial order 0 in the operator. I thus changed the `apply` method of the `LocalAdvectionDgOperator` accordingly (again all checks removed here for clarity):

```cpp
template <class VectorType>
void apply(const ConstDiscreteFunction<SpaceType, VectorType>& source,
           LocalDiscreteFunction<SpaceType, VectorType>& local_range) const
{
  const auto& entity = local_range.entity();
  const auto local_mass_matrix =
      entity.geometry().volume()
      * std::pow(local_range.basis().evaluate(ReferenceElements<D, d>::general(entity.type()).position(0, 0))[0], 2);
  const auto u_inside = source.local_discrete_function(entity);
  for (auto&& intersection : Dune::intersections(grid_layer_, entity)) {
    if (intersection.neighbor()) {
      const auto neighbor = intersection.outside();
      const auto u_outside = source.local_discrete_function(neighbor);
      const auto x_intersection = ReferenceElements<D, d - 1>::general(intersection.type()).position(0, 0);
      const auto x_entity = intersection.geometryInInside().global(x_intersection);
      const auto x_neighbor = intersection.geometryInOutside().global(x_intersection);
      const auto normal = intersection.unitOuterNormal(x_intersection);
      const auto g = numerical_flux_(
          *flux_.local_function(entity), u_inside->evaluate(x_entity), u_outside->evaluate(x_neighbor), normal);
      local_range.vector().add(0, (g * intersection.geometry().volume()) / local_mass_matrix);
    }
  }
}
```

Using this generic operator takes 39s, as opposed to 33s. More in [part 6](Playing-with-Finite-Volumes-in-dune-gdt,-part-6).