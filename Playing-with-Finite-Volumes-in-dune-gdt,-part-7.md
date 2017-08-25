Coming from [part 6](Playing-with-Finite-Volumes-in-dune-gdt,-part-6), the next step is to allow for an arbitrary basis (not only arbitrary order but also arbitrary amount of basis functions). This adds some loops and some local matrices and vectors to `LocalAdvectionDgOperator`, and we need to use a linear solver to invert the local mass matrix:

```cpp


  template <class VectorType>
  void apply(const ConstDiscreteFunction<SpaceType, VectorType>& source,
             LocalDiscreteFunction<SpaceType, VectorType>& local_range) const
  {
    const auto& entity = local_range.entity();
    const auto& basis = local_range.basis();
    const auto local_flux = flux_.local_function(entity);
    XT::LA::CommonDenseMatrix<R> local_mass_matrix(basis.size(), basis.size(), 0.);
    XT::LA::CommonDenseVector<R> local_advection_op(basis.size(), 0.);
    const auto volume_integrand_order = std::max(ssize_t(0), ssize_t(basis.order()) - 1);
    // loop over all quadrature points
    for (const auto& quadrature_point :
         QuadratureRules<D, d>::rule(entity.type(), boost::numeric_cast<int>(volume_integrand_order))) {
      const auto xx = quadrature_point.position();
      const auto integration_factor = entity.geometry().integrationElement(xx);
      const auto quadrature_weight = quadrature_point.weight();
      const auto basis_values = basis.evaluate(xx);
      // compute mass matrix
      for (size_t ii = 0; ii < basis.size(); ++ii)
        for (size_t jj = 0; jj < basis.size(); ++jj)
          local_mass_matrix.add_to_entry(
              ii, jj, integration_factor * quadrature_weight * (basis_values[ii] * basis_values[jj]));
    }
    const auto u_inside = source.local_discrete_function(entity);
    const auto intersection_it_end = grid_layer_.iend(entity);
    for (auto intersection_it = grid_layer_.ibegin(entity); intersection_it != intersection_it_end; ++intersection_it) {
      const auto& intersection = *intersection_it;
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
          const auto g =
              numerical_flux_(*local_flux, u_inside->evaluate(x_entity), u_outside->evaluate(x_neighbor), normal);
          for (size_t jj = 0; jj < basis.size(); ++jj)
            local_advection_op[jj] += integration_factor * quadrature_weight * (g * basis_values[jj]);
        }
      }
    }

    XT::LA::CommonDenseVector<R> local_solution(basis.size(), 0.);
    XT::LA::make_solver(local_mass_matrix).apply(local_advection_op, local_solution);
    auto& local_range_vector = local_range.vector();
    for (size_t ii = 0; ii < basis.size(); ++ii)
      local_range_vector.set(ii, local_solution[ii]);
}
```

This is the point where we really take a hit: running this local operator takes 02m4s...

More in [part 8](Playing-with-Finite-Volumes-in-dune-gdt,-part-8).