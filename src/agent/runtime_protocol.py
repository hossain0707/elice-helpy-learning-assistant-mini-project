
# Record the adapted implementation, checkpoint, prompt and native-template identity.
# These hashes describe code prepared here, not the old project's results.
AGENT_IMPLEMENTATION_HASHES = {'src/agent/knowledge_base.py': 'a64026cdd639a3824d512a5a947b0cc913088fc0120f8603ebea762ea4dddec2', 'src/tools/educational.py': 'afa2d7740a42b5a9d400b69d3bc879eadd83d02d6e865cae5a0fe6b79f8d4cd5', 'src/agent/react.py': 'f9b7ec5a16ea86107b7dcdaf5cd4f28d92c7efb9d3ca3f66afd551bb586bb6a0'}
AGENT_RUNTIME_PROTOCOL = {
    "model_id": CONFIG["model_id"], "model_revision": CONFIG["model_revision"],
    "selected_checkpoint": lfm_training_report["checkpoint_relative"],
    "checkpoint_files": checkpoint_manifest,
    "tokenizer_template_sha256": hashlib.sha256(tokenizer.chat_template.encode()).hexdigest(),
    "knowledge_sha256": knowledge_fingerprint(), "implementation_hashes": AGENT_IMPLEMENTATION_HASHES,
    "action_system_sha256": hashlib.sha256(ACTION_SYSTEM.encode()).hexdigest(),
    "final_system_sha256": hashlib.sha256(FINAL_SYSTEM.encode()).hexdigest(),
    "decoding": {"do_sample": False, "max_new_tokens": 512, "enable_thinking": False,
                 "grammar": "xgrammar JSON schema", "max_model_calls": MAX_STEPS},
    "dependencies": agent_dependency_versions,
    "adaptation": "Established Variant A; LFM3 native tokenizer template and newly selected LFM3 weights. Compatibility pending actual execution."
}
preserve_json(RUN_ROOT / "agent/runtime_protocol.json", AGENT_RUNTIME_PROTOCOL)
