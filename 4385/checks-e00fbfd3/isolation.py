# SPDX-License-Identifier: MIT
# Run with the definitions in tests/test_config_compile_hash.py.
def test_muse_and_dsv41_use_independent_keys(monkeypatch, set_plugin_framework):
    set_plugin_framework("atom")
    muse = SimpleNamespace(model_type="muse_spark_text", architectures=[])
    v41 = SimpleNamespace(model_type="deepseek_v41_text", architectures=[])
    monkeypatch.delenv("ATOM_DSV41_DECODE_WOA_FP8", raising=False)

    def keys(model):
        return (
            _hash(hf_config=model),
            _hash(hf_config=model, muse_swa_hybrid_kv=False),
            _hash(hf_config=model, muse_attn_backend="flydsl"),
        )

    muse_off, v41_off = keys(muse), keys(v41)
    assert len(set(muse_off)) == 3
    monkeypatch.setenv("ATOM_DSV41_DECODE_WOA_FP8", "1")
    assert keys(muse) == muse_off
    assert all(x != y for x, y in zip(v41_off, keys(v41)))
    set_plugin_framework("vllm")
    assert keys(v41) == v41_off
