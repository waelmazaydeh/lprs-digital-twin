"""A small convolutional character recogniser in JAX (segmentation-free inside each of seven fixed cells).
Input: rectified grey crop 32 x 140. Output: 7 x 36 class log-probabilities."""
import jax
import jax.numpy as jnp
import numpy as np
import optax

CH = (16, 32, 64)


def init(seed=0):
    k = jax.random.split(jax.random.PRNGKey(seed), 5)
    he = jax.nn.initializers.he_normal()
    p, cin = {}, 1
    for i, c in enumerate(CH):
        p[f"w{i}"], p[f"b{i}"], cin = he(k[i], (3, 3, cin, c)), jnp.zeros(c), c
    p["d0"], p["e0"] = he(k[3], (4 * 5 * CH[-1], 192)), jnp.zeros(192)     # one cell: 4 rows, 5 columns
    p["d1"], p["e1"] = he(k[4], (192, 36)) * .1, jnp.zeros(36)
    return p


def logits(p, x, key=None, drop=0.2):
    m, s = x.mean((1, 2), keepdims=True), x.std((1, 2), keepdims=True)
    h = ((x - m) / (s + 1e-3))[..., None]
    for i in range(3):
        h = jax.lax.conv_general_dilated(h, p[f"w{i}"], (1, 1), "SAME", dimension_numbers=("NHWC", "HWIO", "NHWC")) + p[f"b{i}"]
        h = jax.nn.relu(h)
        win = (1, 2, 2, 1)
        h = jax.lax.reduce_window(h, -jnp.inf, jax.lax.max, win, win, "SAME") if i < 2 else \
            jax.lax.reduce_window(h, -jnp.inf, jax.lax.max, (1, 2, 1, 1), (1, 2, 1, 1), "SAME")
    n = h.shape[0]                                       # (n, 4, 35, C) -> seven cells of five columns
    h = h.reshape(n, 4, 7, 5, CH[-1]).transpose(0, 2, 1, 3, 4).reshape(n, 7, -1)
    h = jax.nn.relu(h @ p["d0"] + p["e0"])
    if key is not None:
        h = h * jax.random.bernoulli(key, 1 - drop, h.shape) / (1 - drop)
    return h @ p["d1"] + p["e1"]


def train(x, y, epochs=6, batch=128, lr=1.5e-3, seed=0, log=print):
    """x uint8 (n,32,140); y (n,7)."""
    p = init(seed)
    steps = epochs * (len(x) // batch)
    opt = optax.adamw(optax.cosine_decay_schedule(lr, steps), weight_decay=1e-4)
    st = opt.init(p)

    def loss(p, a, b, key):
        return optax.softmax_cross_entropy_with_integer_labels(logits(p, a, key), b).mean()

    @jax.jit
    def step(p, st, a, b, key):
        l, g = jax.value_and_grad(loss)(p, a, b, key)
        u, st = opt.update(g, st, p)
        return optax.apply_updates(p, u), st, l

    rng, key, run = np.random.default_rng(seed), jax.random.PRNGKey(seed + 1), 0.0
    n = 0
    for e in range(epochs):
        order = rng.permutation(len(x))
        for i in range(0, len(x) - batch + 1, batch):
            j = order[i:i + batch]
            key, sub = jax.random.split(key)
            p, st, l = step(p, st, x[j].astype(np.float32) / 255, y[j], sub)
            run, n = run + float(l), n + 1
        log(f"epoch {e + 1}: loss {run / n:.4f}")
        run, n = 0.0, 0
    return p


@jax.jit
def _probs(p, x):
    return jax.nn.softmax(logits(p, x))


def predict(p, x, batch=512):
    """Character indices and their softmax confidences for uint8 crops."""
    chars, conf = [], []
    for i in range(0, len(x), batch):
        a = x[i:i + batch]
        full = np.zeros((batch, *x.shape[1:]), np.float32)
        full[:len(a)] = a.astype(np.float32) / 255
        q = np.asarray(_probs(p, full))[:len(a)]
        chars.append(q.argmax(-1)); conf.append(q.max(-1))
    return np.concatenate(chars), np.concatenate(conf)


def save(p, path):
    np.savez_compressed(path, **{k: np.asarray(v, np.float32) for k, v in p.items()})


def load(path):
    d = np.load(path)
    return {k: jnp.asarray(d[k]) for k in d.files}
