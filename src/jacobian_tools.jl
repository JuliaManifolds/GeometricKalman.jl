function default_jacobian_p_discrete(
        M_arg::AbstractManifold,
        M_val::AbstractManifold,
        f;
        jacobian_basis_arg::AbstractBasis = DefaultOrthonormalBasis(),
        jacobian_basis_val::AbstractBasis = DefaultOrthonormalBasis(),
        retraction::AbstractRetractionMethod = _filter_retraction(M_arg),
        inverse_retraction::AbstractInverseRetractionMethod = _filter_inverse_retraction(
            M_val,
        ),
    )
    return function jacobian_p(p, q, w, t)
        f_val = f(p, q, w, t)
        function local_state(c)
            X = get_vector(M_arg, p, c, jacobian_basis_arg)
            y = f(retract(M_arg, p, X, retraction), q, w, t)
            Y = inverse_retract(M_val, f_val, y, inverse_retraction)
            return get_coordinates(M_val, f_val, Y, jacobian_basis_val)
        end
        return ForwardDiff.jacobian(local_state, zeros(manifold_dimension(M_arg)))
    end
end

function default_jacobian_w_discrete(
        M::AbstractManifold,
        f;
        jacobian_basis::AbstractBasis = DefaultOrthonormalBasis(),
        inverse_retraction::AbstractInverseRetractionMethod = _filter_inverse_retraction(
            M,
        ),
    )
    return function jacobian_w(p, q, w, t)
        fp = f(p, q, w, t)
        function local_noise(v)
            Y = inverse_retract(M, fp, f(p, q, v, t), inverse_retraction)
            return get_coordinates(M, fp, Y, jacobian_basis)
        end
        return ForwardDiff.jacobian(local_noise, w)
    end
end
