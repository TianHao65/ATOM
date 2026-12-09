# Verifying the ATOM adapter

The ATOM environment and attention-copy regression suites passed 189 tests at `b27a7fec`. The command used the serving image with GPUs hidden. [Test output](atom-cpu-tests.log)

```sh
python3 -m pytest -q --noconftest -p no:cacheprovider \
  tests/test_vllm_deepseek_v41_attention_copy.py tests/test_envs.py
```

The ATOM release branch imports AITER's speculative sampling API during engine startup. To reproduce the serving comparison, start from ROCm/aiter `e62e1a7e` and apply the four-file patch below. The Python, HIP and regression test files match AITER PR #2 byte-for-byte. The JIT configuration adds one entry, with the same parsed values as the measured build. [Compatible-provider patch](aiter-e62e1a7e-csa.patch) · [Patch application and source checks](backport-verification.json) · [AFDEAPAC base startup check](base-compatibility.json)
