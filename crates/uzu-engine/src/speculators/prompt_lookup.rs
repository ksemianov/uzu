use std::{str::FromStr, sync::OnceLock};

use crate::{
    backends::common::{
        Backend, BufferRef, CommandBufferEncoding, Context, CpuBuffer, DeviceCapabilities, Kernels,
        gpu_types::trie::TrieNode, kernel::LinearizeChainKernel,
    },
    config::{
        model::language_model::{LanguageModelConfig, PromptLookupDevice},
        token_codec::AnyTokenCodecConfig,
    },
    encodable_block::{batch_topology::BatchTopology, decoder::Decoder, sampling::PRng},
    speculators::dflash_tfm::{DFlashTfmSpeculator, DFlashTfmTreeConstructionMethod, DFlashTfmTreeShape, TreeProposal},
};

/// Controls proposals from repeated text in local replies.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PromptLookupMode {
    Auto,
    On,
    Off,
}

impl FromStr for PromptLookupMode {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value {
            "auto" => Ok(Self::Auto),
            "on" => Ok(Self::On),
            "off" => Ok(Self::Off),
            _ => Err(format!("expected auto, on or off, got {value:?}")),
        }
    }
}

static PROCESS_MODE: OnceLock<Result<PromptLookupMode, String>> = OnceLock::new();

impl PromptLookupMode {
    /// Set once at startup, before any chat reads UZU_PROMPT_LOOKUP.
    pub fn set_process_default(self) -> Result<(), &'static str> {
        PROCESS_MODE.set(Ok(self)).map_err(|_| "prompt lookup mode is already set")
    }

    pub(crate) fn current() -> Result<Self, String> {
        PROCESS_MODE
            .get_or_init(|| match std::env::var_os("UZU_PROMPT_LOOKUP") {
                Some(value) => value.to_string_lossy().parse().map_err(|error| format!("UZU_PROMPT_LOOKUP {error}")),
                None => Ok(Self::Auto),
            })
            .clone()
    }
}

pub(crate) struct LookupPolicy {
    budget: Option<u32>,
    automatic: bool,
}

impl LookupPolicy {
    pub(crate) fn new<B: Backend>(
        config: &LanguageModelConfig,
        context: &B::Context,
        decoder: &Decoder<B>,
        speculator: Option<&DFlashTfmSpeculator<B>>,
        bundled: bool,
    ) -> Self {
        let budget = if !context.device_capabilities().contains(DeviceCapabilities::GLOBAL_BUFFERS_CPU_ACCESSIBLE)
            || !decoder.speculation_supported()
            || decoder.has_ngram_embeddings()
        {
            None
        } else {
            Self::draft_budget(bundled, speculator.and_then(|s| s.make_shape(None)).as_ref())
        };
        Self::for_device(
            budget,
            &config.token_codec_config,
            &config.prompt_lookup_devices,
            B::NAME,
            context.device_name(),
            std::env::var_os("UZU_TFM_SHAPE").is_some(),
        )
    }

    fn draft_budget(
        bundled: bool,
        shape: Option<&DFlashTfmTreeShape>,
    ) -> Option<u32> {
        let Some(shape) = shape else {
            // A disabled drafter must not turn into standalone speculation.
            return (!bundled).then_some(8);
        };
        // A branching tree can be wider than its longest legal chain.
        let rows = shape.tree_budget.min(shape.max_tree_depth);
        (rows >= 2 && matches!(shape.construction_method, DFlashTfmTreeConstructionMethod::Weaver { .. }))
            .then_some(rows)
    }

    fn for_device(
        budget: Option<u32>,
        codec: &AnyTokenCodecConfig,
        devices: &[PromptLookupDevice],
        backend: &str,
        device: Option<&str>,
        custom_shape: bool,
    ) -> Self {
        // The raw engine does not know which part of a reasoning response is visible.
        let reasoning = matches!(codec, AnyTokenCodecConfig::ChatCodecConfig(chat)
            if chat.reasoning_config.is_some() || chat.response_format.as_ref().is_some_and(|f| f.reasoning_pattern.is_some()));
        let automatic = !reasoning
            && !custom_shape
            && devices.iter().any(|entry| entry.backend == backend && Some(entry.device.as_str()) == device);
        Self {
            budget,
            automatic,
        }
    }

    pub(crate) fn budget_for(
        &self,
        mode: PromptLookupMode,
    ) -> Result<Option<u32>, &'static str> {
        match mode {
            PromptLookupMode::Off => Ok(None),
            PromptLookupMode::Auto => Ok(self.budget.filter(|_| self.automatic)),
            PromptLookupMode::On if self.budget.is_none() => {
                Err("requires a compatible shared-memory verifier and either Weaver or no bundled drafter")
            },
            PromptLookupMode::On => Ok(self.budget),
        }
    }
}

const MAX_MATCH: usize = 64;

pub(crate) fn minimum_match(weaver: bool) -> Result<usize, String> {
    static WEAVER: OnceLock<Result<usize, String>> = OnceLock::new();
    static STANDALONE: OnceLock<Result<usize, String>> = OnceLock::new();
    let (setting, name) = if weaver {
        (&WEAVER, "UZU_PROMPT_LOOKUP_WEAVER_MIN_MATCH")
    } else {
        (&STANDALONE, "UZU_PROMPT_LOOKUP_STANDALONE_MIN_MATCH")
    };
    setting
        .get_or_init(|| match std::env::var_os(name) {
            None => Ok(6),
            Some(s) => s
                .to_str()
                .and_then(|s| s.parse().ok())
                .filter(|n| (1..=MAX_MATCH).contains(n))
                .ok_or_else(|| format!("{name} must be an integer from 1 to {MAX_MATCH}")),
        })
        .clone()
}

pub(crate) struct PromptLookup<B: Backend> {
    pub(crate) budget: u32,
    pub(crate) min_match: usize,
    chain: [<B::Kernels as Kernels<B>>::LinearizeChainKernel; 2],
}

impl<B: Backend> PromptLookup<B> {
    pub(crate) fn new(
        context: &B::Context,
        budget: u32,
        min_match: usize,
    ) -> Result<Self, B::Error> {
        Ok(Self {
            budget,
            min_match,
            chain: [
                <B::Kernels as Kernels<B>>::LinearizeChainKernel::new(context, false)?,
                <B::Kernels as Kernels<B>>::LinearizeChainKernel::new(context, true)?,
            ],
        })
    }

    pub(crate) fn encode(
        &self,
        root: impl BufferRef<B>,
        draft: &[u64],
        position: u32,
        prng: &PRng,
        stochastic: bool,
        command_buffer: &mut B::Encoder,
    ) -> Result<TreeProposal<B>, B::Error> {
        let n = self.budget as usize;
        debug_assert_eq!(draft.len() + 1, n);
        let mut guesses = command_buffer.allocate_constant(draft.len() * size_of::<u32>())?;
        for (dst, &id) in guesses.as_slice_mut::<u32>().iter_mut().zip(draft) {
            *dst = id as u32;
        }
        let context = command_buffer.context();
        let mut nodes = context.create_buffer_gpu(n * size_of::<TrieNode>())?;
        let mut token_ids = context.create_buffer_gpu(n * size_of::<u32>())?;
        let mut seeds = stochastic.then(|| context.create_buffer_gpu(n * size_of::<u64>())).transpose()?;
        self.chain[usize::from(stochastic)].encode(
            &guesses,
            root,
            &mut nodes,
            &mut token_ids,
            seeds.as_mut(),
            self.budget - 1,
            self.budget,
            prng.seed(),
            position,
            command_buffer,
        );
        Ok(TreeProposal {
            topology: BatchTopology::trie(nodes, self.budget, true),
            token_ids,
            seeds,
        })
    }
}

/// Match only the emitted reply against the pre-existing input. Never wait for a token on the GPU.
pub(crate) fn continuation(
    tokens: &[u64],
    returned: usize,
    position: u32,
    budget: u32,
    vocab_size: usize,
    min_match: usize,
) -> Option<&[u64]> {
    const WINDOW: usize = 8192;
    let (input, reply) = tokens.split_at(tokens.len().checked_sub(returned)?);
    let key = &reply[reply.len().checked_sub(min_match)?..];
    let source = &input[input.len().saturating_sub(WINDOW)..];
    // On a pipelined one-token step the real root is still being sampled.
    // The chain kernel takes that root from the GPU. Skip its source counterpart.
    let skip = match tokens.len().checked_sub(position as usize)? {
        0 => 1,
        1 => 0,
        _ => return None,
    };
    let width = budget as usize - 1;
    let mut best = 0;
    let mut proposal = None;
    for (start, candidate) in source.windows(min_match + skip + width).enumerate().rev() {
        if &candidate[..min_match] != key {
            continue;
        }
        let end = start + min_match;
        let max = MAX_MATCH.min(reply.len()).min(end);
        let mut matched = min_match;
        while matched < max && source[end - matched - 1] == reply[reply.len() - matched - 1] {
            matched += 1;
        }
        if matched > best {
            best = matched;
            let draft = &candidate[min_match + skip..];
            // Avoid copying a value that the reply just changed.
            let repeats_change = matched < max && draft.contains(&source[end - matched - 1]);
            proposal = (!repeats_change).then_some(draft);
            if matched == max {
                break;
            }
        }
    }
    proposal.filter(|draft| draft.iter().all(|&id| id < vocab_size as u64))
}

#[cfg(test)]
#[path = "../../unit/speculators/prompt_lookup_test.rs"]
mod tests;
