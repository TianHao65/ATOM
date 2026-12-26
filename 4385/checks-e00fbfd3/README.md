# ATOM #4385 · December 26 merge checks

[Commit e00fbfd3](https://github.com/ROCm/ATOM/commit/e00fbfd331c65dfd977481c72f95a46fee1c1fcb) merges `3b3b1303` into `6d38a453`. The resolution keeps the Muse SWA and backend factors and appends the V4.1 projection factors outside the Muse condition. The standalone projection kernel is unchanged.

- [431 focused CPU tests passed](cpu.log). The suite covered the projection, environment and compile cache tests plus the model-specific Muse backend check.
- [One extra isolation check passed](isolation.log). The [test](isolation.py) ran alongside the definitions from `tests/test_config_compile_hash.py` in a temporary copy. It checks that Muse responds to both its SWA and backend settings, ignores the V4.1 flag, and leaves the V4.1 projection switch effective only in native mode.

The [serving retest](../serving-20261225/) and [GSM8K scores](../gsm8k/scores.json) are from `6d38a453`. GPU results on the merged revision are pending.
