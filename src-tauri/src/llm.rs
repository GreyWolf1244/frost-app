//! Cleanup pass with a small local LLM (Qwen2.5-1.5B-Instruct, Q4_K_M) via llama.cpp.
//! The model stays loaded; each request uses a fresh small context, greedy
//! decoding and a short token budget so it finishes in a second or two.

use crate::models::{self, LLM};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::sampling::LlamaSampler;
use serde::{Deserialize, Serialize};
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};

static BACKEND: OnceLock<LlamaBackend> = OnceLock::new();

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CleanResult {
    pub status: String,
    pub text: String,
}

pub struct Llm {
    path: PathBuf,
    model: Mutex<Option<&'static LlamaModel>>,
    /// One generation at a time.
    busy: Mutex<()>,
}

const SYSTEM: &str = "You fix speech-to-text transcripts for a chat app. You get the recent chat for context and one transcript the user just dictated.\n\
Reply with JSON only: {\"status\":\"ok\"|\"fixed\"|\"unsure\",\"text\":\"...\"}\n\
- \"fixed\": you corrected it. Fix words the recognizer clearly misheard (use the chat context and common sense), remove filler (um, uh, er), stutters, accidentally repeated words and false starts. Add missing basic punctuation.\n\
- \"ok\": it is already fine. Put the transcript in text unchanged.\n\
- \"unsure\": something is clearly wrong but you can't tell what was meant. Put the transcript in text unchanged.\n\
Never add new information, never answer or reply to the message, never rephrase or make it more formal. Keep the speaker's own words, slang, tone and meaning.";

const EXAMPLES: &[(&str, &str)] = &[
    (
        "Transcript: um so I I think we should uh meet at the the library at four",
        r#"{"status":"fixed","text":"So I think we should meet at the library at four."}"#,
    ),
    (
        "Transcript: sounds good see you there",
        r#"{"status":"ok","text":"sounds good see you there"}"#,
    ),
    (
        "Chat:\nAlex: is the robot code working\nTranscript: yeah the autonomous routine works now but the claw stall sometimes",
        r#"{"status":"fixed","text":"Yeah, the autonomous routine works now but the claw stalls sometimes."}"#,
    ),
    (
        "Transcript: can you grab the flim from the zorp after practice",
        r#"{"status":"unsure","text":"can you grab the flim from the zorp after practice"}"#,
    ),
];

fn threads() -> i32 {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 8) as i32
}

fn chatml(context: &[String], text: &str) -> String {
    let mut s = format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n");
    for (u, a) in EXAMPLES {
        s.push_str(&format!("<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"));
    }
    let mut user = String::new();
    if !context.is_empty() {
        user.push_str("Chat:\n");
        for line in context.iter().rev().take(6).rev() {
            let line: String = line.chars().take(300).collect();
            user.push_str(&line.replace("<|", "<"));
            user.push('\n');
        }
    }
    user.push_str("Transcript: ");
    user.push_str(&text.replace("<|", "<"));
    s.push_str(&format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"));
    s
}

fn backend() -> Result<&'static LlamaBackend, String> {
    if let Some(b) = BACKEND.get() {
        return Ok(b);
    }
    let mut b = LlamaBackend::init().map_err(|e| format!("llama backend: {e}"))?;
    b.void_logs();
    let _ = BACKEND.set(b);
    BACKEND.get().ok_or_else(|| "llama backend".to_string())
}

impl Llm {
    pub fn new(models_dir: &Path) -> Self {
        Llm { path: models::dest_path(models_dir, &LLM), model: Mutex::new(None), busy: Mutex::new(()) }
    }

    pub fn is_loaded(&self) -> bool {
        self.model.lock().map(|g| g.is_some()).unwrap_or(false)
    }

    pub fn ensure_loaded(&self) -> Result<&'static LlamaModel, String> {
        let mut g = self.model.lock().map_err(|_| "LLM lock poisoned")?;
        if let Some(m) = *g {
            return Ok(m);
        }
        if !self.path.is_file() {
            return Err("The cleanup model isn't downloaded yet".into());
        }
        let backend = backend()?;
        let params = LlamaModelParams::default();
        let model = LlamaModel::load_from_file(backend, &self.path, &params).map_err(|e| format!("Couldn't load the cleanup model: {e}"))?;
        // Kept for the life of the app so contexts can borrow it freely.
        let model: &'static LlamaModel = Box::leak(Box::new(model));
        *g = Some(model);
        Ok(model)
    }

    pub fn cleanup(&self, text: &str, context: &[String]) -> Result<CleanResult, String> {
        let text = text.trim();
        let unchanged = |status: &str| CleanResult { status: status.into(), text: text.to_string() };
        if text.split_whitespace().count() < 2 {
            return Ok(unchanged("ok"));
        }
        let model = self.ensure_loaded()?;
        let backend = backend()?;
        let _busy = self.busy.lock().map_err(|_| "LLM lock poisoned")?;

        let prompt = chatml(context, text);
        let vocab = model.vocab();
        let tokens = vocab.tokenize(prompt.as_bytes(), false, true);
        let n_prompt = tokens.len();
        let text_tokens = vocab.tokenize(text.as_bytes(), false, false).len();
        let max_new = (text_tokens * 3 / 2 + 24).clamp(32, 320);
        let n_ctx = (n_prompt + max_new + 16).next_power_of_two().max(1024) as u32;

        let t = threads();
        let cparams = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(n_ctx))
            .with_n_batch(n_ctx)
            .with_n_threads(t)
            .with_n_threads_batch(t);
        let mut ctx = model.new_context(backend, cparams).map_err(|e| format!("LLM context: {e}"))?;

        let mut batch = LlamaBatch::new(n_ctx as usize, 1);
        let last = n_prompt.saturating_sub(1);
        for (i, tok) in tokens.iter().enumerate() {
            batch.add(*tok, i as i32, &[0], i == last).map_err(|e| e.to_string())?;
        }
        ctx.decode(&mut batch).map_err(|e| format!("LLM decode: {e}"))?;

        let mut sampler = LlamaSampler::greedy();
        let mut out: Vec<u8> = Vec::new();
        let mut pos = n_prompt as i32;
        let mut parsed: Option<CleanResult> = None;
        for _ in 0..max_new {
            let tok = sampler.sample(&ctx, batch.n_tokens() - 1);
            sampler.accept(tok);
            if vocab.is_eog(tok) {
                break;
            }
            out.extend(vocab.token_to_piece(tok, false, None));
            if out.last() == Some(&b'}') {
                if let Some(r) = parse(&out) {
                    parsed = Some(r);
                    break;
                }
            }
            batch.clear();
            batch.add(tok, pos, &[0], true).map_err(|e| e.to_string())?;
            pos += 1;
            ctx.decode(&mut batch).map_err(|e| format!("LLM decode: {e}"))?;
        }
        let r = match parsed.or_else(|| parse(&out)) {
            Some(r) => r,
            None => return Ok(unchanged("ok")),
        };
        Ok(sanity(text, r))
    }
}

fn parse(out: &[u8]) -> Option<CleanResult> {
    let s = String::from_utf8_lossy(out);
    let start = s.find('{')?;
    let end = s.rfind('}')?;
    if end <= start {
        return None;
    }
    let mut r: CleanResult = serde_json::from_str(&s[start..=end]).ok()?;
    r.status = r.status.trim().to_lowercase();
    r.text = r.text.trim().to_string();
    Some(r)
}

fn words(s: &str) -> Vec<String> {
    s.split_whitespace()
        .map(|w| w.trim_matches(|c: char| !c.is_alphanumeric()).to_lowercase())
        .filter(|w| !w.is_empty())
        .collect()
}

/// Guard rails for a small model: reject "fixes" that add content or rewrite
/// too much, and treat no-op fixes as ok.
fn sanity(original: &str, r: CleanResult) -> CleanResult {
    let keep = |status: &str| CleanResult { status: status.into(), text: original.to_string() };
    match r.status.as_str() {
        "unsure" => keep("unsure"),
        "fixed" => {
            if r.text.is_empty() {
                return keep("ok");
            }
            let a = words(original);
            let b = words(&r.text);
            if a == b && original.trim() == r.text.trim() {
                return keep("ok");
            }
            // Cleanup only removes or swaps words, so it shouldn't grow much.
            if b.len() > a.len() + 2 + a.len() / 5 || b.len() * 3 < a.len() {
                return keep("ok");
            }
            // Most of the new words should already be in the original.
            let novel = b.iter().filter(|w| !a.contains(w)).count();
            if novel > 2 + b.len() / 3 {
                return keep("ok");
            }
            CleanResult { status: "fixed".into(), text: r.text }
        }
        _ => keep("ok"),
    }
}
