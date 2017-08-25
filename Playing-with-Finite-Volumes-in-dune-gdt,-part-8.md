Coming from [part 7](Playing-with-Finite-Volumes-in-dune-gdt,-part-7), the final step for the DG oeprator is to add the volume intergal to `LocalAdvectionDgOperator`:

```cpp
template <class VectorType>
void apply(const ConstDiscreteFunction<SpaceType, VectorType>& source,
           LocalDiscreteFunction<SpaceType, VectorType>& local_range) const
{
  const auto& entity = local_range.entity();
  // prepare local functions
  const auto& basis = local_range.basis();
  const auto local_flux = flux_.local_function(entity);
  const auto local_source_en = source.local_function(entity);
  // prepare local containers
  XT::LA::CommonDenseMatrix<R> local_mass_matrix(basis.size(), basis.size(), 0.);
  XT::LA::CommonDenseVector<R> local_advection_op(basis.size(), 0.);
  // create volume quadrature
  const auto volume_integrand_order =
      (local_flux->order() * local_source_en->order()) + (std::max(ssize_t(0), ssize_t(basis.order()) - 1));
  // loop over all quadrature points
  for (const auto& quadrature_point :
       QuadratureRules<D, d>::rule(entity.type(), boost::numeric_cast<int>(volume_integrand_order))) {
    const auto xx = quadrature_point.position();
    // integration factors
    const auto integration_factor = entity.geometry().integrationElement(xx);
    const auto quadrature_weight = quadrature_point.weight();
    // evaluate everything
    const auto basis_values = basis.evaluate(xx);
    const auto basis_jacobians = basis.jacobian(xx);
    const auto source_value = local_source_en->evaluate(xx);
    const auto flux_value = local_flux->evaluate(xx, source_value);
    // compute mass matrix
    for (size_t ii = 0; ii < basis.size(); ++ii)
      for (size_t jj = 0; jj < basis.size(); ++jj)
        local_mass_matrix.add_to_entry(
            ii, jj, integration_factor * quadrature_weight * (basis_values[ii] * basis_values[jj]));
    // compute volume part of advection operator
    for (size_t jj = 0; jj < basis.size(); ++jj)
      local_advection_op[jj] += integration_factor * quadrature_weight * -1. * (basis_jacobians[jj][0] * flux_value);
  }
  // walk the neighbors
  const auto intersection_it_end = grid_layer_.iend(entity);
  for (auto intersection_it = grid_layer_.ibegin(entity); intersection_it != intersection_it_end; ++intersection_it) {
    const auto& intersection = *intersection_it;
    if (intersection.neighbor()) {
      const auto neighbor = intersection.outside();
      const auto local_source_ne = source.local_function(neighbor);
      const auto face_integrand_order =
          basis.order() + local_flux->order() * std::max(local_source_en->order(), local_source_ne->order());
      for (const auto& quadrature_point :
           QuadratureRules<D, d - 1>::rule(intersection.type(), boost::numeric_cast<int>(face_integrand_order))) {
        const auto x_intersection = quadrature_point.position();
        const auto integration_factor = intersection.geometry().integrationElement(x_intersection);
        const auto quadrature_weight = quadrature_point.weight();
        const auto normal = intersection.unitOuterNormal(x_intersection);
        const auto x_entity = intersection.geometryInInside().global(x_intersection);
        const auto x_neighbor = intersection.geometryInOutside().global(x_intersection);
        // evaluate everything
        const auto basis_values = basis.evaluate(x_entity);
        const auto g = numerical_flux_(
            *local_flux, local_source_en->evaluate(x_entity), local_source_ne->evaluate(x_neighbor), normal);
        for (size_t jj = 0; jj < basis.size(); ++jj) {
          local_advection_op[jj] += integration_factor * quadrature_weight * (g * basis_values[jj]);
        }
      }
    }
  }
  XT::LA::CommonDenseVector<R> local_DoF_vector(basis.size(), 0.);
  XT::LA::make_solver(local_mass_matrix).apply(local_advection_op, local_DoF_vector);
  for (size_t ii = 0; ii < basis.size(); ++ii)
    local_range.vector().set(ii, local_DoF_vector[ii]);
}
```

Running this local operator takes 2m8s, so only 4s longer than the one in part 7. More in [part 9](Playing-with-Finite-Volumes-in-dune-gdt,-part-9).