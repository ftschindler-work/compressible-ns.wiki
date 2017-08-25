Coming from [part 5](Playing-with-Finite-Volumes-in-dune-gdt,-part-5), the next extension is to go further into the direction of DG methods. There, the current operator is applied on the intersections for higher order basis functions, in addition to a volume integral. So, as a first test, we use a generic quadrature in `LocalAdvectionDgOperator`:

```cpp
template <class VectorType>
void apply(const ConstDiscreteFunction<SpaceType, VectorType>& source,
           LocalDiscreteFunction<SpaceType, VectorType>& local_range) const
{
  const auto& entity = local_range.entity();
  const auto& basis = local_range.basis();
  const auto local_flux = flux_.local_function(entity);
  R local_mass_matrix = 0.;
  R face_integral = 0.;
  const auto volume_integrand_order = std::max(ssize_t(0), ssize_t(basis.order()) - 1);
  // loop over all quadrature points
  for (const auto& quadrature_point :
       QuadratureRules<D, d>::rule(entity.type(), boost::numeric_cast<int>(volume_integrand_order))) {
    const auto xx = quadrature_point.position();
    const auto integration_factor = entity.geometry().integrationElement(xx);
    const auto quadrature_weight = quadrature_point.weight();
    const auto basis_values = basis.evaluate(xx);
    // compute mass matrix
    local_mass_matrix += integration_factor * quadrature_weight * (basis_values[0] * basis_values[0]);
  }
  const auto u_inside = source.local_discrete_function(entity);
  for (auto&& intersection : Dune::intersections(grid_layer_, entity)) {
    if (intersection.neighbor()) {
      const auto neighbor = intersection.outside();
      const auto u_outside = source.local_discrete_function(neighbor);
      const auto face_integrand_order =
          basis.order() + local_flux->order() * std::max(u_inside->order(), u_outside->order());
      for (const auto& quadrature_point :
           QuadratureRules<D, d - 1>::rule(intersection.type(), boost::numeric_cast<int>(face_integrand_order))) {
        const auto x_intersection = quadrature_point.position();
        const auto integration_factor = intersection.geometry().integrationElement(x_intersection);
        const auto quadrature_weight = quadrature_point.weight();
        const auto normal = intersection.unitOuterNormal(x_intersection);
        const auto x_entity = intersection.geometryInInside().global(x_intersection);
        const auto x_neighbor = intersection.geometryInOutside().global(x_intersection);
        const auto basis_values = basis.evaluate(x_entity);
        // compute numerical flux
        const auto g =
            numerical_flux_(*local_flux, u_inside->evaluate(x_entity), u_outside->evaluate(x_neighbor), normal);
        face_integral += integration_factor * quadrature_weight * (g * basis_values[0]);
      }
    }
  }
  local_range.vector().add(0, face_integral / local_mass_matrix);
}
```

Since we still use the FV space here, this operator is equvalent to the one from [part 5](Playing-with-Finite-Volumes-in-dune-gdt,-part-5), and we only measure the overhead induced by calling the quadrature. Running this operator took 45s, so we really take a hit here when using a generic operator for a simple FV space.

More in [part 7](Playing-with-Finite-Volumes-in-dune-gdt,-part-7).