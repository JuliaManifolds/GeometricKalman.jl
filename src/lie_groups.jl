# Use the Lie group exponential and logarithm, including on product manifolds.
# LieGroups 0.1.12 evaluates norm(Ω) and acos at the identity. Their singular
# derivatives can turn a perfectly regular exp/log Jacobian into NaNs.
struct InvariantExponentialRetraction <: AbstractRetractionMethod end
struct InvariantLogarithmicInverseRetraction <: AbstractInverseRetractionMethod end

const Rotation3 = Union{typeof(SpecialOrthogonalGroup(3)), typeof(Manifolds.Rotations(3))}
const RigidMotion = Union{Rotation3, SpecialEuclideanGroup}

_filter_retraction(M) = default_retraction_method(M)
_filter_retraction(::RigidMotion) = InvariantExponentialRetraction()
_filter_retraction(M::ProductManifold) = ProductRetraction(map(_filter_retraction, M.manifolds)...)

_filter_inverse_retraction(M) = default_inverse_retraction_method(M)
_filter_inverse_retraction(::RigidMotion) = InvariantLogarithmicInverseRetraction()
function _filter_inverse_retraction(M::ProductManifold)
    return InverseProductRetraction(map(_filter_inverse_retraction, M.manifolds)...)
end

function ManifoldsBase.retract_fused!(
        M::RigidMotion, q, p, X, t::Number, m::InvariantExponentialRetraction,
    )
    return retract!(M, q, p, t * X, m)
end

function ManifoldsBase.retract!(
        M::RigidMotion, q, p, X, ::InvariantExponentialRetraction,
    )
    Ω = M isa Rotation3 ? X : submanifold_component(M, X, :Rotation)
    s = sum(abs2, Ω) / 2
    if size(Ω, 1) ∉ (2, 3) || s > 1.0e-4
        return exp!(M, q, p, X)
    end
    # Rodrigues' formula and the left Jacobian, expanded in s = θ².
    a = 1 - s / 6 + s^2 / 120 - s^3 / 5040
    b = 1 / 2 - s / 24 + s^2 / 720 - s^3 / 40320
    c = 1 / 6 - s / 120 + s^2 / 5040 - s^3 / 362880
    Ω² = Ω * Ω
    if M isa Rotation3
        return copyto!(q, p * (I + a * Ω + b * Ω²))
    end
    v = submanifold_component(M, X, :Translation)
    R = submanifold_component(M, p, :Rotation)
    r = submanifold_component(M, p, :Translation)
    t = r + R * ((I + b * Ω + c * Ω²) * v)
    U = R * (I + a * Ω + b * Ω²)
    copyto!(q, p)
    submanifold_component(M, q, :Rotation) .= U
    submanifold_component(M, q, :Translation) .= t
    return q
end

function ManifoldsBase.inverse_retract!(
        M::RigidMotion, X, p, q, ::InvariantLogarithmicInverseRetraction,
    )
    R = M isa Rotation3 ? p : submanifold_component(M, p, :Rotation)
    U = R' * (M isa Rotation3 ? q : submanifold_component(M, q, :Rotation))
    n = size(U, 1)
    if n ∉ (2, 3) || n - tr(U) > 1.0e-4
        log!(M, X, p, q)
        return X
    end
    # asin(sin θ) / sin θ and the inverse left Jacobian near the identity.
    A = (U - U') / 2
    s = sum(abs2, A) / 2
    Ω = (1 + s / 6 + 3 * s^2 / 40 + 5 * s^3 / 112) * A
    M isa Rotation3 && return copyto!(X, Ω)
    θ² = sum(abs2, Ω) / 2
    b = 1 / 12 + θ² / 720 + θ²^2 / 30240
    t = R' * (submanifold_component(M, q, :Translation) - submanifold_component(M, p, :Translation))
    fill!(X, 0)
    submanifold_component(M, X, :Rotation) .= Ω
    submanifold_component(M, X, :Translation) .= (I - Ω / 2 + b * Ω^2) * t
    return X
end

# Tangents are already left trivialized in LieGroups. In these coordinates
# invariant transport is the identity, also for a Lie factor of a product.
struct InvariantTransport <: AbstractVectorTransportMethod end
function ManifoldsBase.vector_transport_to!(::AbstractLieGroup, Y, p, X, q, ::InvariantTransport)
    return copyto!(Y, X)
end

_filter_transport(M) = default_vector_transport_method(M)
_filter_transport(::AbstractLieGroup) = InvariantTransport()
_filter_transport(M::ProductManifold) = ProductVectorTransport(map(_filter_transport, M.manifolds)...)
