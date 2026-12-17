//! Cleanup pass with a small local LLM (Qwen2.5-1.5B-Instruct, Q4_K_M) via llama.cpp.
//! The model stays loaded; each request uses a fresh small context, greedy
//! decoding and a short token budget so it finishes in a second or two.

use crate::models::{self, LLM};
use llama_cpp_2::context::params::LlamaContextParams;
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::token::LlamaToken;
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
    /// Long-lived context whose KV cache keeps the fixed prompt prefix.
    /// The mutex also makes generations run one at a time.
    session: Mutex<Option<Session>>,
}

struct Session {
    ctx: LlamaContext<'static>,
    prefix: Vec<LlamaToken>,
    prefix_ready: bool,
}

const N_CTX: u32 = 4096;

const SYSTEM: &str = "You fix speech-to-text transcripts for a chat app. You get the recent chat for context and one transcript the user just dictated.\n\
Reply with JSON only: {\"status\":\"ok\"|\"fixed\"|\"unsure\",\"text\":\"...\"}\n\
- \"fixed\": you corrected it. Fix words the recognizer clearly misheard (use the chat context and common sense), remove filler (um, uh, er), stutters, accidentally repeated words and false starts. Add missing basic punctuation.\n\
- \"ok\": it is already fine. Put the transcript in text unchanged.\n\
- \"unsure\": something is clearly wrong but you can't tell what was meant. Put the transcript in text unchanged.\n\
Never add new information, never answer or reply to the message, never rephrase or make it more formal. Keep the speaker's own words, slang, tone and meaning.";

const EXAMPLES: &[(&str, &str)] = &[
    (
        "Transcript: Um, so I I think we should, uh, meet at the the library at four.",
        r#"{"status":"fixed","text":"So I think we should meet at the library at four."}"#,
    ),
    (
        "Transcript: Sounds good, see you there.",
        r#"{"status":"ok","text":"Sounds good, see you there."}"#,
    ),
    (
        "Chat:\nAlex: is the robot code working\nTranscript: Yeah, the autonomous routine works now, but the claw stall sometimes.",
        r#"{"status":"fixed","text":"Yeah, the autonomous routine works now, but the claw stalls sometimes."}"#,
    ),
    (
        "Transcript: Can you grab the flim from the zorp after practice?",
        r#"{"status":"unsure","text":"Can you grab the flim from the zorp after practice?"}"#,
    ),
];

fn threads() -> i32 {
    std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).clamp(2, 8) as i32
}

/// The fixed part of the prompt (system + examples). Its KV cache is computed
/// once and reused for every request.
fn prefix_prompt() -> String {
    let mut s = format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n");
    for (u, a) in EXAMPLES {
        s.push_str(&format!("<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n"));
    }
    s
}

fn request_prompt(context: &[String], text: &str) -> String {
    let mut user = String::new();
    if !context.is_empty() {
        user.push_str("Chat:\n");
        let mut budget = 1200usize;
        let lines: Vec<String> = context.iter().rev().take(6).map(|l| l.chars().take(240).collect::<String>()).collect();
        let mut kept = Vec::new();
        for l in lines {
            if l.len() > budget {
                break;
            }
            budget -= l.len();
            kept.push(l);
        }
        for l in kept.iter().rev() {
            user.push_str(&l.replace("<|", "<").replace('\n', " "));
            user.push('\n');
        }
    }
    user.push_str("Transcript: ");
    user.push_str(&text.replace("<|", "<"));
    format!("<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n")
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
        Llm { path: models::dest_path(models_dir, &LLM), model: Mutex::new(None), session: Mutex::new(None) }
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
        // Kept for the life of the app so the context can borrow it.
        let model: &'static LlamaModel = Box::leak(Box::new(model));
        *g = Some(model);
        Ok(model)
    }

    /// Load the model and pre-compute the prompt prefix so the first cleanup is fast.
    pub fn warm_up(&self) -> Result<(), String> {
        let model = self.ensure_loaded()?;
        let mut g = self.session.lock().map_err(|_| "LLM lock poisoned")?;
        let sess = session(&mut *g, model)?;
        ensure_prefix(sess)
    }

    pub fn cleanup(&self, text: &str, context: &[String]) -> Result<CleanResult, String> {
        let text = text.trim();
        let unchanged = |status: &str| CleanResult { status: status.into(), text: text.to_string() };
        if text.split_whitespace().count() < 2 {
            return Ok(unchanged("ok"));
        }
        let model = self.ensure_loaded()?;
        let vocab = model.vocab();
        let mut g = self.session.lock().map_err(|_| "LLM lock poisoned")?;
        let sess = session(&mut *g, model)?;
        ensure_prefix(sess)?;

        let n_prefix = sess.prefix.len();
        let req = vocab.tokenize(request_prompt(context, text).as_bytes(), false, true);
        let text_tokens = vocab.tokenize(text.as_bytes(), false, false).len();
        let max_new = (text_tokens * 3 / 2 + 24).clamp(32, 400);
        if n_prefix + req.len() + max_new + 8 > N_CTX as usize {
            return Ok(unchanged("ok")); // too long to clean up; leave it as sent
        }

        // Drop the previous request, keep the cached prefix.
        sess.ctx.clear_kv_cache_seq(Some(0), Some(n_prefix as u32), None).map_err(|e| e.to_string())?;

        let mut batch = LlamaBatch::new(N_CTX as usize, 1);
        let last = req.len().saturating_sub(1);
        for (i, tok) in req.iter().enumerate() {
            batch.add(*tok, (n_prefix + i) as i32, &[0], i == last).map_err(|e| e.to_string())?;
        }
        sess.ctx.decode(&mut batch).map_err(|e| format!("LLM decode: {e}"))?;

        let mut sampler = LlamaSampler::greedy();
        let mut out: Vec<u8> = Vec::new();
        let mut pos = (n_prefix + req.len()) as i32;
        let mut parsed: Option<CleanResult> = None;
        for _ in 0..max_new {
            let tok = sampler.sample(&sess.ctx, batch.n_tokens() - 1);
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
            sess.ctx.decode(&mut batch).map_err(|e| format!("LLM decode: {e}"))?;
        }
        let r = match parsed.or_else(|| parse(&out)) {
            Some(r) => r,
            None => return Ok(unchanged("ok")),
        };
        Ok(finish(text, sanity(text, context, r)))
    }
}

fn session<'a>(slot: &'a mut Option<Session>, model: &'static LlamaModel) -> Result<&'a mut Session, String> {
    if slot.is_none() {
        let t = threads();
        let cparams = LlamaContextParams::default()
            .with_n_ctx(NonZeroU32::new(N_CTX))
            .with_n_batch(N_CTX)
            .with_n_threads(t)
            .with_n_threads_batch(t);
        let ctx = model.new_context(backend()?, cparams).map_err(|e| format!("LLM context: {e}"))?;
        let prefix = model.vocab().tokenize(prefix_prompt().as_bytes(), false, true);
        *slot = Some(Session { ctx, prefix, prefix_ready: false });
    }
    Ok(slot.as_mut().unwrap())
}

fn ensure_prefix(sess: &mut Session) -> Result<(), String> {
    if sess.prefix_ready {
        return Ok(());
    }
    sess.ctx.clear_kv_cache();
    let mut batch = LlamaBatch::new(sess.prefix.len().max(1), 1);
    for (i, tok) in sess.prefix.iter().enumerate() {
        batch.add(*tok, i as i32, &[0], false).map_err(|e| e.to_string())?;
    }
    sess.ctx.decode(&mut batch).map_err(|e| format!("LLM decode: {e}"))?;
    sess.prefix_ready = true;
    Ok(())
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

/// Guard rails for a small model: reject "fixes" that add content, copy the
/// chat context, or rewrite too much. Punctuation/case-only changes count as ok
/// so messages aren't edited for nothing.
fn sanity(original: &str, context: &[String], r: CleanResult) -> CleanResult {
    let keep = |status: &str| CleanResult { status: status.into(), text: original.to_string() };
    match r.status.as_str() {
        "unsure" => keep("unsure"),
        "fixed" => {
            if r.text.is_empty() {
                return keep("ok");
            }
            let a = words(original);
            let b = words(&r.text);
            if a == b {
                return keep("ok"); // only punctuation or capitalisation changed
            }
            // Cleanup removes or swaps words; it should never grow the message.
            if b.len() > a.len() + 1 || b.len() * 2 < a.len() {
                return keep("ok");
            }
            // Most of the result should be the speaker's own words.
            let novel: Vec<&String> = b.iter().filter(|w| !a.contains(w)).collect();
            if novel.len() > 2.max(a.len() / 4) {
                return keep("ok");
            }
            // Never pull words over from other people's messages.
            let ctx_words: Vec<String> = context.iter().flat_map(|l| words(l)).collect();
            let copied = novel.iter().filter(|w| w.len() > 3 && ctx_words.contains(w)).count();
            if copied > 1 {
                return keep("ok");
            }
            CleanResult { status: "fixed".into(), text: r.text }
        }
        _ => keep("ok"),
    }
}

const FILLERS: &[&str] = &["um", "umm", "uh", "uhh", "uhm", "er", "erm", "hmm", "mm"];

/// Deterministic filler removal ("um", "uh", ...), applied after the model so
/// those always go even when the small model keeps them.
fn strip_fillers(text: &str) -> String {
    let mut out: Vec<String> = Vec::new();
    let mut cap_next = false;
    for (i, tok) in text.split_whitespace().enumerate() {
        let core: String = tok.chars().filter(|c| c.is_alphanumeric()).collect::<String>().to_lowercase();
        if FILLERS.contains(&core.as_str()) {
            let end = tok.chars().last().unwrap_or(' ');
            if let Some(prev) = out.last_mut() {
                if matches!(end, '.' | '?' | '!') {
                    while prev.ends_with(',') {
                        prev.pop();
                    }
                    prev.push(end);
                    cap_next = true;
                } else if end == ',' && prev.ends_with(',') {
                    prev.pop();
                }
            } else if i == 0 {
                cap_next = tok.chars().next().map(|c| c.is_uppercase()).unwrap_or(false);
            }
            continue;
        }
        let mut t = tok.to_string();
        if cap_next {
            let mut cs = t.chars();
            if let Some(f) = cs.next() {
                t = f.to_uppercase().collect::<String>() + cs.as_str();
            }
            cap_next = false;
        }
        out.push(t);
    }
    if out.is_empty() {
        return text.to_string();
    }
    out.join(" ")
}

fn finish(original: &str, r: CleanResult) -> CleanResult {
    if r.status == "unsure" {
        return r;
    }
    let candidate = if r.status == "fixed" { r.text.as_str() } else { original };
    let cleaned = strip_fillers(candidate);
    if words(&cleaned) != words(original) {
        CleanResult { status: "fixed".into(), text: cleaned }
    } else {
        CleanResult { status: "ok".into(), text: original.to_string() }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fillers() {
        assert_eq!(strip_fillers("Um, hey, are we still, uh, meeting at the park later?"), "Hey, are we still meeting at the park later?");
        assert_eq!(strip_fillers("So, um, basically yes."), "So basically yes.");
        assert_eq!(strip_fillers("I think so, uh."), "I think so.");
        assert_eq!(strip_fillers("Uh-oh, that broke."), "Uh-oh, that broke.");
        assert_eq!(strip_fillers("um"), "um");
    }

    #[test]
    fn guards() {
        let ctx = vec!["Coach: tournament is saturday".to_string()];
        let r = sanity(
            "I need to fix the the intake.",
            &ctx,
            CleanResult { status: "fixed".into(), text: "Coach: tournament is Saturday. I need to fix the intake.".into() },
        );
        assert_eq!(r.status, "ok");
        let r = sanity("Did you finish the math home work?", &[], CleanResult { status: "fixed".into(), text: "Did you finish the math homework?".into() });
        assert_eq!(r.status, "fixed");
        let r = finish("Sounds good.", CleanResult { status: "ok".into(), text: "Sounds good.".into() });
        assert_eq!(r.status, "ok");
        let r = finish("Um, sounds good.", CleanResult { status: "ok".into(), text: "Um, sounds good.".into() });
        assert_eq!((r.status.as_str(), r.text.as_str()), ("fixed", "Sounds good."));
    }
}
