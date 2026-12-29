//! Keep the runtime's actual config entrypoints aligned with the allocation contract.

use amafloat_core::model_config::tied_embeddings;
use amafloat_engine::{llama, qwen35};
use serde_json::{Value, json};

fn config_path(dir: &tempfile::TempDir, config: &Value) -> std::path::PathBuf {
    let path = dir.path().join("config.json");
    std::fs::write(&path, serde_json::to_vec(config).unwrap()).unwrap();
    path
}

fn tiny_text() -> Value {
    json!({
        "hidden_size": 8, "intermediate_size": 16, "num_hidden_layers": 1,
        "num_attention_heads": 2, "num_key_value_heads": 1, "head_dim": 4,
        "vocab_size": 16, "sliding_window": 8, "layer_types": ["full_attention"],
        "rms_norm_eps": 1e-6,
        "rope_parameters": { "full_attention": { "rope_theta": 10000.0 },
            "sliding_attention": { "rope_theta": 10000.0 } }
    })
}

#[test]
fn gemma_config_uses_nested_tie_and_its_default() {
    let dir = tempfile::tempdir().unwrap();
    let mut text = tiny_text();
    text["hidden_activation"] = "gelu_pytorch_tanh".into();
    let mut config = json!({ "model_type": "gemma4", "tie_word_embeddings": false, "text_config": text });
    // Existing validation rejects missing architecture metadata, regardless of tie policy.
    assert!(llama::Config::from_file(&config_path(&dir, &config)).unwrap_err().to_string().contains("text_config.model_type"));
    config["text_config"]["model_type"] = "gemma4_text".into();
    assert!(llama::Config::from_file(&config_path(&dir, &config)).unwrap().tie_word_embeddings);
    for tied in [false, true] {
        config["tie_word_embeddings"] = (!tied).into();
        config["text_config"]["tie_word_embeddings"] = tied.into();
        let actual = llama::Config::from_file(&config_path(&dir, &config)).unwrap();
        assert_eq!(actual.tie_word_embeddings, tied);
        assert_eq!(actual.tie_word_embeddings, tied_embeddings(&config));
    }
}

#[test]
fn lfm_config_preserves_default_and_explicit_untied_weights() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = tiny_text();
    config["model_type"] = "lfm3".into();
    config["use_sandwich_norm"] = true.into();
    assert!(llama::Config::from_file(&config_path(&dir, &config)).unwrap().tie_word_embeddings);
    config["tie_word_embeddings"] = false.into();
    assert!(!llama::Config::from_file(&config_path(&dir, &config)).unwrap().tie_word_embeddings);
}

#[test]
fn muse_config_uses_nested_tie_and_its_default() {
    let dir = tempfile::tempdir().unwrap();
    let mut text = tiny_text();
    text["model_type"] = "muse_glimmer_text".into();
    text["qk_scale_factor"] = 1.0.into();
    text["rope_parameters"] = json!({ "rope_theta": 10000.0 });
    let mut config = json!({ "model_type": "muse_glimmer", "tie_word_embeddings": true, "text_config": text });
    assert!(!llama::Config::from_file(&config_path(&dir, &config)).unwrap().tie_word_embeddings);
    config["tie_word_embeddings"] = false.into();
    config["text_config"]["tie_word_embeddings"] = true.into();
    assert!(llama::Config::from_file(&config_path(&dir, &config)).unwrap().tie_word_embeddings);
}

#[test]
fn qwen35_config_uses_the_outer_tie_setting() {
    let dir = tempfile::tempdir().unwrap();
    let mut config: Value = serde_json::from_str(include_str!("fixtures/sensenova_loop/config.json")).unwrap();
    for tied in [false, true] {
        config["tie_word_embeddings"] = tied.into();
        config["text_config"]["tie_word_embeddings"] = (!tied).into();
        assert_eq!(qwen35::Config::from_file(&config_path(&dir, &config)).unwrap().1, tied);
    }
}
