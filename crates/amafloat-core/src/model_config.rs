//! Shared interpretation of checkpoint metadata used by loaders and allocation estimates.

use serde_json::Value;

/// Whether the supported model configuration uses its token embedding as the output head.
///
/// Accepts a complete config.json or the text configuration of Gemma 4 / Muse Glimmer.
/// Qwen3.5 reads the outer setting even when its architecture lives in `text_config`;
/// Gemma and Muse use the text setting. LFM3 and Gemma default to tied embeddings.
/// Qwen4 always loads a separate output head in the current engine.
pub fn tied_embeddings(config: &Value) -> bool {
    let (effective, default) = match config["model_type"].as_str() {
        Some("qwen4_moe" | "qwen4_moe_text") => return false,
        Some("gemma4") => (&config["text_config"], true),
        Some("muse_glimmer") => (&config["text_config"], false),
        Some("lfm3" | "gemma4_text") => (config, true),
        _ => (config, false),
    };
    effective["tie_word_embeddings"].as_bool().unwrap_or(default)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::tied_embeddings;

    #[test]
    fn model_defaults_and_explicit_settings() {
        for (model_type, default) in [("llama", false), ("lfm3", true), ("gemma4_text", true), ("muse_glimmer_text", false)] {
            assert_eq!(tied_embeddings(&json!({ "model_type": model_type })), default, "{model_type}");
            for tied in [false, true] {
                assert_eq!(tied_embeddings(&json!({ "model_type": model_type, "tie_word_embeddings": tied })), tied, "{model_type}");
            }
        }
    }

    #[test]
    fn nested_models_read_their_effective_setting() {
        for (model_type, default) in [("gemma4", true), ("muse_glimmer", false)] {
            assert_eq!(tied_embeddings(&json!({ "model_type": model_type, "tie_word_embeddings": !default, "text_config": {} })), default);
            for tied in [false, true] {
                assert_eq!(
                    tied_embeddings(&json!({ "model_type": model_type, "tie_word_embeddings": !tied,
                    "text_config": { "tie_word_embeddings": tied } })),
                    tied
                );
            }
        }
        assert!(tied_embeddings(&json!({ "model_type": "qwen3_5", "tie_word_embeddings": true,
            "text_config": { "tie_word_embeddings": false } })));
        assert!(!tied_embeddings(&json!({ "model_type": "qwen3_5", "text_config": { "tie_word_embeddings": true } })));
        assert!(!tied_embeddings(&json!({ "model_type": "qwen4_moe", "tie_word_embeddings": true })));
    }
}
