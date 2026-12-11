import subprocess
import sys
import tempfile
import unittest


def check_layout(size, iterations):
    import numpy as np

    from IRIS import fit_transform

    data = np.random.default_rng(42).normal(size=(size, 3))
    time = np.linspace(0, 1, size)
    result = fit_transform(
        data, time, rho=0.0, n_threads=1, n_trees=2, n_neighbors=4,
        n_propagations=1, n_negatives=2, n_iterations=iterations,
    )
    assert result.shape == (size, 2)
    assert np.isfinite(result).all()


class SmallInputTests(unittest.TestCase):
    def test_layout_with_fewer_than_100_points_per_worker(self):
        self.run_layout(size=64, iterations=0)

    def test_layout_with_fewer_than_ten_million_iterations(self):
        self.run_layout(size=200, iterations=1)

    def run_layout(self, size, iterations):
        # A native arithmetic error can terminate the test process.
        with tempfile.TemporaryDirectory() as directory:
            result = subprocess.run(
                [sys.executable, __file__, "--check-layout",
                 str(size), str(iterations)],
                cwd=directory, capture_output=True, text=True, timeout=90,
            )
        self.assertEqual(result.returncode, 0, (result.stdout + result.stderr)[-2000:])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--check-layout"]:
        check_layout(*(int(value) for value in sys.argv[2:]))
    else:
        unittest.main()
