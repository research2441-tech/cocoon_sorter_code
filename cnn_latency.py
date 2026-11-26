import pickle, time, numpy as np, jax, jax.numpy as jnp
from cnn import Net, RES
params, mu, sd = pickle.load(open(f"{RES}/cnn_params_0.pkl", "rb"))
m = Net(); f = jax.jit(lambda x: m.apply(params, x))
x = jnp.zeros((5, 96, 96, 1)); f(x).block_until_ready()
t = time.perf_counter()
for _ in range(200): f(x).block_until_ready()
lat = (time.perf_counter() - t) / 200 * 1000
np.save(f"{RES}/cnn_latency.npy", lat); print("ms per cocoon (5 crops):", lat)
