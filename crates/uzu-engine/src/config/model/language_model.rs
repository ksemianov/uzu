use uzu_engine_macros::uzu_config;

use crate::config::{decoder::DecoderConfig, model::generation::GenerationConfig, vision::VisionConfig};

#[uzu_config(super::ModelConfig)]
pub struct LanguageModelConfig {
    pub decoder_config: DecoderConfig,
    pub generation_config: GenerationConfig,
    #[serde(default)]
    pub vision_config: Option<VisionConfig>,
    /// Only list backend and device pairs validated for this exact package.
    #[serde(default)]
    pub prompt_lookup_devices: Box<[PromptLookupDevice]>,
}

#[uzu_config]
pub struct PromptLookupDevice {
    pub backend: String,
    pub device: String,
}
