"""Test first-encounter switches under the original joint microscopic fit."""
import tempfile

from measure import Sample, TEST, compile_kernel, fits, np, panel, uniforms, write


def first_encounters(kernel, name, theta):
    # A switch is a strict crossing for one listener. Apply the threshold
    # within each latent trust draw, before averaging the indicator.
    data = panel(name)
    draws = uniforms(48, 909)
    sample = Sample(kernel, data, TEST, 39, draws)
    predicted = np.stack([
        Sample(kernel, data, TEST, 39, draws[:, :, j:j+1]).predict("both", theta)
        for j in range(draws.shape[2])
    ])
    # Verify that this draw-wise replay recovers the original one-step forecast.
    np.testing.assert_allclose(predicted.mean(axis=0), sample.predict("both", theta),
                               atol=1e-10, rtol=0)
    for i, seed in enumerate(TEST):
        u, y = sample.u[i], sample.y[i]
        for lower in range(0, 50, 10):
            mask = (u >= lower) & (u < lower+10)
            count = mask.sum()
            observed = (y[mask] > 50).sum()
            neutral = (y[mask] == 50).sum()
            expected = (predicted[:, i, mask] > 50).sum(axis=-1).mean()
            yield name, seed, lower, count, observed, neutral, expected


def run():
    params = fits()
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        kernel = compile_kernel(tmp)
        for name in ("haiku", "luna"):
            rows.extend(first_encounters(kernel, name, params[name, "both"]))
    write("switching.csv", ["model", "seed", "lower", "n", "switched",
                            "undecided", "expected"], rows)


if __name__ == "__main__":
    run()
