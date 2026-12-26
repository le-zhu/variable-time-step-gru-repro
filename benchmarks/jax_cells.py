"""FP32 JAX/XLA scan implementations of all evaluated model variants for single-core CPU timing."""

from __future__ import annotations

from functools import lru_cache

from rategru.models import DOPRI5_ERR, DOPRI5_ROWS, resolve_variant_tag


@lru_cache(maxsize=8)
def make_jax_dopri5_flow(limit: int = 96, rtol: float = 1e-3, atol: float = 1e-4):
    """Build a JIT-compatible per-interval adaptive Dormand-Prince 5(4) integrator in JAX."""
    import jax
    import jax.numpy as jnp

    def rms(x):
        return jnp.sqrt(jnp.mean(x * x) + jnp.array(1e-30, dtype=x.dtype))

    def update_sum(coeffs, values, h):
        pieces = [(c * h) * v for c, v in zip(coeffs, values) if c != 0.0]
        return sum(pieces[1:], pieces[0])

    def vf(s, params):
        a, b, c, dt = params
        return dt * (jnp.tanh(s @ a.T + b) @ c.T)

    def initial(f, y, f0):
        scale = atol + rtol * jnp.abs(y)
        d0 = rms(y / scale)
        d1 = rms(f0 / scale)
        h0 = jnp.where((d0 < 1e-5) | (d1 < 1e-5), 1e-6, 0.01 * d0 / jnp.maximum(d1, 1e-20))
        d2 = rms((f(y + h0 * f0) - f0) / scale) / h0
        largest = jnp.maximum(d1, d2)
        h1 = jnp.where(largest <= 1e-15, jnp.maximum(1e-6, 1e-3 * h0), (0.01 / jnp.maximum(largest, 1e-20)) ** 0.2)
        return jnp.minimum(100.0 * h0, h1)

    def step(carry, params):
        t, proposed, s, k1 = carry
        h = jnp.minimum(proposed, 1.0 - t)
        ks = [k1]
        candidate = s
        for row in DOPRI5_ROWS:
            candidate = s + update_sum(row, ks, h)
            ks.append(vf(candidate, params))
        scale = atol + rtol * jnp.maximum(jnp.abs(s), jnp.abs(candidate))
        ratio = rms(update_sum(DOPRI5_ERR, ks, h) / scale)
        accept = ratio <= 1.0
        floor = jnp.where(ratio < 1.0, 1.0, 0.2)
        growth = jnp.minimum(10.0, jnp.maximum(floor, 0.9 / jnp.maximum(ratio, 1e-25) ** 0.2))
        new_h = jax.lax.stop_gradient(h * growth)
        new_t = jnp.where(proposed >= 1.0 - t, 1.0, t + h)
        next_carry = (
            jnp.where(accept, new_t, t),
            new_h,
            jnp.where(accept, candidate, s),
            jnp.where(accept, ks[-1], k1),
        )
        return next_carry, accept

    def flow(s, a, b, c, dt):
        params = (a, b, c, dt)
        k0 = vf(s, params)
        h0 = initial(lambda v: vf(v, params), s, k0)
        init_carry = (jnp.zeros((), s.dtype), h0, s, k0)
        zero = jnp.int32(0)

        def cond(loop):
            i, _acc, carry = loop
            return (i < limit) & (carry[0] < 1.0)

        def body(loop):
            i, acc, carry = loop
            carry, ok = step(carry, params)
            return i + 1, acc + ok.astype(jnp.int32), carry

        n, acc, carry = jax.lax.while_loop(cond, body, (zero, zero, init_carry))
        return carry[2], jnp.stack((acc, n - acc, (carry[0] < 1.0).astype(jnp.int32)))

    return flow


def build_jax_forecast_functions(
    variant: str,
    state_dict: dict,
    scale_h: float,
    *,
    known_points: int = 100,
    total_points: int = 1000,
    diagnostics: bool = False,
):
    """Compile (prepare_prefix_fn, predict_suffix_fn) in FP32 JAX for single-sequence timing."""
    import jax
    import jax.numpy as jnp

    tag = resolve_variant_tag(variant)
    is_ode = tag == "ode"
    is_euler = tag == "ode_euler"
    is_nf = tag == "hc_nf"
    if diagnostics and not is_ode:
        raise ValueError("Solver step diagnostics are only defined for adaptive Dopri5 ODE-RNN")

    w = {k: jnp.asarray(v.detach().cpu().numpy(), dtype=jnp.float32) for k, v in state_dict.items()}
    prefix = "gru_" if (is_ode or is_euler or is_nf) else ""
    flow = make_jax_dopri5_flow(96) if is_ode else None
    scale_f32 = jnp.float32(scale_h)

    def linear(x, key):
        return x @ w[key + ".weight"].T + w[key + ".bias"]

    def cell(state, fb, row):
        dt = row[5]
        counts = None
        if is_ode:
            state, counts = flow(state, w["ode_func.0.weight"], w["ode_func.0.bias"], w["ode_func.2.weight"], dt)
            state = jnp.where(counts[2] == 0, state, jnp.nan)
        elif is_euler:
            dh = jnp.tanh(linear(state, "ode_func.0")) @ w["ode_func.2.weight"].T
            state = state + dt * dh

        if is_ode or is_euler:
            inp = jnp.stack((row[0], row[1], fb, row[2]))
        elif is_nf:
            inp = row[:3]
        else:
            inp = jnp.concatenate((row[:3], fb[None]))
            if tag == "dtinput":
                inp = jnp.concatenate((inp, dt[None]))

        def gate(k):
            return linear(inp, prefix + "w" + k) + state @ w[prefix + "u" + k + ".weight"].T

        reset = jax.nn.sigmoid(gate("r"))
        target = jnp.tanh(linear(inp, prefix + "wh") + (reset * state) @ w[prefix + "uh.weight"].T)
        z = gate("z")
        if tag in ("hardcut", "expcap", "globalexp", "hc32", "hc_nf", "hc_original"):
            q = jax.nn.softplus(z) * dt
            if tag == "expcap":
                a = jnp.where(q <= 0.8, q, 1.0 - 0.2 * jnp.exp(-jnp.maximum(q - 0.8, 0.0) / 0.2))
            elif tag == "globalexp":
                a = -jnp.expm1(-q)
            else:
                a = jnp.minimum(q, 1.0)
        else:
            a = jax.nn.sigmoid(z)
            if tag == "dtscaled":
                a = a * dt
        return state + a * (target - state), counts

    @jax.jit
    def prepare(x):
        hidden = w[prefix + "uz.weight"].shape[0]
        if known_points <= 1:
            # Cold-start / H0-only case (e.g., Material C where known_points == 1)
            return jnp.zeros(hidden, jnp.float32), x[0, 4], x[0 : total_points - 1]
        last_known = known_points - 1

        def step(s, row):
            return cell(s, row[4], row)[0], None

        state = jax.lax.scan(step, jnp.zeros(hidden, jnp.float32), x[:last_known])[0]
        return state, x[last_known, 4], x[last_known : total_points - 1]

    @jax.jit
    def predict(state, h_last, suffix_x):
        def advance(carry, row):
            st, counts = cell(*carry, row)
            out = linear(jax.nn.silu(linear(jax.nn.silu(linear(st, "head.0")), "head.2")), "head.4")[0]
            return (st, out), (counts if diagnostics else out)

        observed = jax.lax.scan(advance, (state, h_last), suffix_x)[1]
        return observed if diagnostics else observed * scale_f32

    return prepare, predict
