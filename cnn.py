"""Deep regression baseline: compact residual CNN that maps a 96x96 crop to diameter (mm)."""
import sys, glob, time, os
import numpy as np
import jax, jax.numpy as jnp
import flax.linen as nn
import optax

RES = "res"


class Block(nn.Module):
    ch: int
    stride: int

    @nn.compact
    def __call__(self, x):
        y = nn.Conv(self.ch, (3, 3), strides=self.stride)(x)
        y = nn.GroupNorm(num_groups=8)(y); y = nn.relu(y)
        y = nn.Conv(self.ch, (3, 3))(y)
        y = nn.GroupNorm(num_groups=8)(y)
        if x.shape[-1] != self.ch or self.stride != 1:
            x = nn.Conv(self.ch, (1, 1), strides=self.stride)(x)
        return nn.relu(x + y)


class Net(nn.Module):
    @nn.compact
    def __call__(self, x):
        x = nn.Conv(24, (5, 5), strides=2)(x); x = nn.relu(x)          # 48
        x = nn.max_pool(x, (2, 2), strides=(2, 2))                      # 24
        x = Block(32, 1)(x)
        x = Block(64, 2)(x)                                             # 12
        x = Block(128, 2)(x)                                            # 6
        x = jnp.mean(x, axis=(1, 2))
        x = nn.relu(nn.Dense(64)(x))
        return nn.Dense(1)(x)[:, 0]


def load_train():
    X, y = [], []
    for f in sorted(glob.glob(f"{RES}/A_1*_train.npz")):
        d = np.load(f)
        X.append(d["crops"].reshape(-1, 96, 96)); y.append(np.repeat(d["D"], d["crops"].shape[1]))
    return np.concatenate(X), np.concatenate(y)


def train(seed, epochs=10, bs=64):
    X, y = load_train()
    mu, sd = y.mean(), y.std()
    rng = np.random.default_rng(seed)
    model = Net()
    params = model.init(jax.random.PRNGKey(seed), jnp.zeros((1, 96, 96, 1)))
    steps = epochs * (len(X) // bs)
    tx = optax.adamw(optax.warmup_cosine_decay_schedule(0, 2e-3, 200, steps), weight_decay=1e-4)
    st = tx.init(params)

    @jax.jit
    def step(p, s, xb, yb):
        def lf(p):
            return jnp.mean(optax.huber_loss(model.apply(p, xb), yb, delta=1.0))
        l, g = jax.value_and_grad(lf)(p)
        u, s = tx.update(g, s, p)
        return optax.apply_updates(p, u), s, l

    for ep in range(epochs):
        idx = rng.permutation(len(X)); t0 = time.time(); L = []
        for b in range(len(X) // bs):
            j = idx[b * bs:(b + 1) * bs]
            xb = X[j].astype(np.float32) / 255.0
            if rng.random() < 0.5: xb = xb[:, :, ::-1]
            if rng.random() < 0.5: xb = xb[:, ::-1, :]
            k = rng.integers(4); xb = np.rot90(xb, k, axes=(1, 2))
            # photometric jitter
            xb = xb * rng.uniform(0.85, 1.15, (len(j), 1, 1)) + rng.uniform(-0.05, 0.05, (len(j), 1, 1))
            params, st, l = step(params, st, jnp.asarray(xb[..., None]), jnp.asarray((y[j] - mu) / sd))
            L.append(float(l))
        print(f"seed {seed} ep {ep} loss {np.mean(L):.4f} {time.time()-t0:.0f}s", flush=True)
    return model, params, mu, sd


def predict(model, params, mu, sd, crops):
    f = jax.jit(lambda x: model.apply(params, x))
    n = crops.shape[0]
    flat = crops.reshape(-1, 96, 96).astype(np.float32) / 255.0
    out = []
    for b in range(0, len(flat), 256):
        out.append(np.asarray(f(jnp.asarray(flat[b:b + 256, :, :, None]))))
    return (np.concatenate(out) * sd + mu).reshape(n, -1)


if __name__ == "__main__":
    import pickle
    mode, seed = sys.argv[1], int(sys.argv[2])
    pf = f"{RES}/cnn_params_{seed}.pkl"
    if mode == "train":
        model, params, mu, sd = train(seed, 10)
        pickle.dump((jax.device_get(params), mu, sd), open(pf, "wb"))
        sys.exit()
    model = Net()
    params, mu, sd = pickle.load(open(pf, "rb"))
    t0 = time.time()
    preds = {}
    for f in sorted(glob.glob(f"{RES}/*_cal.npz") + glob.glob(f"{RES}/*_test.npz") + glob.glob(f"{RES}/*sweep*.npz")):
        name = os.path.basename(f)[:-4]
        sd_seed = int(name.split("_")[1])
        if name.split("_")[2].startswith("sweep"):
            if sd_seed != 200 + seed % 3 or seed >= 3:
                continue
        elif sd_seed != seed:
            continue
        preds[name] = predict(model, params, mu, sd, np.load(f)["crops"])
    # latency probe: 5 crops per cocoon
    x = np.zeros((5, 96, 96), np.uint8)
    predict(model, params, mu, sd, x[None]); t0 = time.time()
    for _ in range(50): predict(model, params, mu, sd, x[None])
    preds["latency"] = np.array([(time.time() - t0) / 50])
    preds["nparams"] = np.array([sum(p.size for p in jax.tree_util.tree_leaves(params))])
    np.savez(f"{RES}/cnn_pred_{seed}.npz", **preds)
    print("saved", list(preds.keys()))
