use std::collections::{HashMap, VecDeque};
use std::path::PathBuf;
use std::time::Duration;

use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::config::{ByokProvider, GlossaryEntry, default_app_data_dir};
use crate::error::TranslateError;
use crate::lang::find_language;
use crate::translate::Translator;

const CHROME_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

#[derive(Debug, Default, Serialize, Deserialize)]
struct SecretFile {
    keys: HashMap<String, String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ByokKeyStatus {
    pub provider: ByokProvider,
    pub has_key: bool,
    pub masked_hint: Option<String>,
    pub key_required: bool,
}

/// Manages BYOK API keys stored in `%LOCALAPPDATA%\velox-overlay\secrets.json`
/// separate from `config.json`. Never returns plaintext keys to the frontend UI.
pub struct ByokSecretStore;

impl ByokSecretStore {
    fn path() -> PathBuf {
        default_app_data_dir().join("secrets.json")
    }

    fn provider_key(provider: ByokProvider) -> &'static str {
        match provider {
            ByokProvider::DeeplFree => "deepl_free",
            ByokProvider::DeeplPro => "deepl_pro",
            ByokProvider::Gemini => "gemini",
            ByokProvider::OpenAiCompatible => "openai_compatible",
            ByokProvider::Ollama => "ollama",
        }
    }

    fn load_file() -> SecretFile {
        let p = Self::path();
        let Ok(raw) = std::fs::read_to_string(p) else {
            return SecretFile::default();
        };
        serde_json::from_str(&raw).unwrap_or_default()
    }

    /// Loads the stored plaintext API key for `provider` from `secrets.json`, if configured.
    pub fn get_key(provider: ByokProvider) -> Option<String> {
        let file = Self::load_file();
        file.keys
            .get(Self::provider_key(provider))
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    /// Saves or removes (`key.trim().is_empty()`) a provider API key in `secrets.json`.
    pub fn save_key(provider: ByokProvider, key: &str) -> Result<(), TranslateError> {
        let path = Self::path();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let mut file = Self::load_file();
        let trimmed = key.trim();
        if trimmed.is_empty() {
            file.keys.remove(Self::provider_key(provider));
        } else {
            file.keys.insert(
                Self::provider_key(provider).to_string(),
                trimmed.to_string(),
            );
        }
        let serialized = serde_json::to_string_pretty(&file)
            .map_err(|e| TranslateError::Tokenizer(e.to_string()))?;
        std::fs::write(path, serialized)?;
        Ok(())
    }

    /// Returns masked presence metadata for `provider` suitable for IPC display in the Control Center.
    pub fn status(provider: ByokProvider) -> ByokKeyStatus {
        let key = Self::get_key(provider);
        let masked_hint = key.as_deref().map(mask_secret_hint);
        ByokKeyStatus {
            provider,
            has_key: key.is_some(),
            masked_hint,
            key_required: provider != ByokProvider::Ollama,
        }
    }
}

/// Masks an API key down to its final 4 characters so UI can confirm presence safely.
pub fn mask_secret_hint(secret: &str) -> String {
    let chars: Vec<char> = secret.trim().chars().collect();
    if chars.len() <= 4 {
        return "••••".to_string();
    }
    let tail: String = chars[chars.len() - 4..].iter().collect();
    format!("••••{tail}")
}

/// Context-aware BYOK translator maintaining a bounded rolling ring buffer of recent
/// `(source, translated)` dialogue turns so Japanese manga/RPG pronouns and tone remain consistent.
pub struct ContextAwareByokTranslator {
    agent: ureq::Agent,
    provider: ByokProvider,
    api_key: Option<String>,
    endpoint: String,
    model: String,
    source_lang: String,
    target_lang: String,
    manga_mode: bool,
    translate_sfx: bool,
    glossary: Vec<GlossaryEntry>,
    context_window: usize,
    history: Mutex<VecDeque<(String, String)>>,
    label: String,
}

impl ContextAwareByokTranslator {
    /// Creates a context-aware BYOK/Ollama translator with default SFX translation and empty glossary.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        provider: ByokProvider,
        api_key: Option<String>,
        endpoint: String,
        model: String,
        source_lang: String,
        target_lang: String,
        manga_mode: bool,
        context_window: usize,
    ) -> Result<Self, TranslateError> {
        Self::new_with_options(
            provider,
            api_key,
            endpoint,
            model,
            source_lang,
            target_lang,
            manga_mode,
            true,
            Vec::new(),
            context_window,
        )
    }

    /// Creates a context-aware BYOK/Ollama translator configured with explicit SFX handling and series glossary.
    #[allow(clippy::too_many_arguments)]
    pub fn new_with_options(
        provider: ByokProvider,
        api_key: Option<String>,
        endpoint: String,
        model: String,
        source_lang: String,
        target_lang: String,
        manga_mode: bool,
        translate_sfx: bool,
        glossary: Vec<GlossaryEntry>,
        context_window: usize,
    ) -> Result<Self, TranslateError> {
        if provider != ByokProvider::Ollama && api_key.as_deref().unwrap_or("").trim().is_empty() {
            return Err(TranslateError::ModelMissing(format!(
                "BYOK provider {:?} için API anahtarı ayarlanmadı.",
                provider
            )));
        }

        let tls = ureq::tls::TlsConfig::builder()
            .provider(ureq::tls::TlsProvider::NativeTls)
            .root_certs(ureq::tls::RootCerts::PlatformVerifier)
            .build();
        let config = ureq::Agent::config_builder()
            .tls_config(tls)
            .timeout_connect(Some(Duration::from_secs(8)))
            .timeout_global(Some(Duration::from_secs(25)))
            .user_agent(CHROME_USER_AGENT)
            .build();
        let agent: ureq::Agent = config.into();

        let label = match provider {
            ByokProvider::DeeplFree => "DeepL Free (Bağlamlı)".to_string(),
            ByokProvider::DeeplPro => "DeepL Pro (Bağlamlı)".to_string(),
            ByokProvider::Gemini => format!("Gemini ({model})"),
            ByokProvider::OpenAiCompatible => format!("OpenAI API ({model})"),
            ByokProvider::Ollama => format!("Ollama Yerel ({model})"),
        };

        Ok(Self {
            agent,
            provider,
            api_key,
            endpoint,
            model,
            source_lang,
            target_lang,
            manga_mode,
            translate_sfx,
            glossary,
            context_window: context_window.min(12),
            history: Mutex::new(VecDeque::with_capacity(context_window.max(1))),
            label,
        })
    }

    /// Clears the rolling dialogue memory ring buffer (e.g. when switching manga chapters or games).
    pub fn clear_context(&self) {
        self.history.lock().clear();
    }

    fn record_history(&self, pairs: &[(String, String)]) {
        if self.context_window == 0 {
            return;
        }
        let mut h = self.history.lock();
        for (src, tr) in pairs {
            if src.trim().is_empty() || tr.trim().is_empty() {
                continue;
            }
            if h.len() >= self.context_window {
                h.pop_front();
            }
            h.push_back((src.clone(), tr.clone()));
        }
    }

    fn format_context_block(&self) -> String {
        let h = self.history.lock();
        if h.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        for (s, t) in h.iter() {
            out.push_str("- ");
            out.push_str(s);
            out.push_str(" => ");
            out.push_str(t);
            out.push('\n');
        }
        out
    }

    fn translate_deepl(&self, texts: &[String]) -> Result<Vec<String>, TranslateError> {
        let api_key = self.api_key.as_deref().unwrap_or("");
        let url = match self.provider {
            ByokProvider::DeeplPro => "https://api.deepl.com/v2/translate",
            _ => "https://api-free.deepl.com/v2/translate",
        };

        let target_code = to_deepl_target(&self.target_lang);
        let mut payload = json!({
            "text": texts,
            "target_lang": target_code,
        });
        if !self.source_lang.eq_ignore_ascii_case("auto")
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert(
                "source_lang".into(),
                json!(to_deepl_source(&self.source_lang)),
            );
        }
        let ctx = self.format_context_block();
        if !ctx.is_empty()
            && let Some(obj) = payload.as_object_mut()
        {
            obj.insert("context".into(), json!(ctx));
        }

        let payload_str = serde_json::to_string(&payload)
            .map_err(|e| TranslateError::Tokenizer(e.to_string()))?;
        let mut resp = self
            .agent
            .post(url)
            .header("Content-Type", "application/json")
            .header("Authorization", &format!("DeepL-Auth-Key {api_key}"))
            .send(payload_str)
            .map_err(|e| TranslateError::DownloadFailed {
                url: url.to_string(),
                reason: e.to_string(),
            })?;

        let body =
            resp.body_mut()
                .read_to_string()
                .map_err(|e| TranslateError::DownloadFailed {
                    url: url.to_string(),
                    reason: e.to_string(),
                })?;

        parse_deepl_response(&body, texts.len())
    }

    fn format_glossary_block(&self) -> String {
        if self.glossary.is_empty() {
            return String::new();
        }
        let mut out = String::new();
        for entry in self.glossary.iter().take(64) {
            let s = entry.source.trim();
            let t = entry.target.trim();
            if s.is_empty() || t.is_empty() {
                continue;
            }
            out.push_str("- ");
            out.push_str(s);
            out.push_str(" -> ");
            out.push_str(t);
            out.push('\n');
        }
        out
    }

    fn build_llm_prompts(&self, texts: &[String]) -> (String, String) {
        let target_name = find_language(&self.target_lang)
            .map(|l| l.name_en)
            .unwrap_or(&self.target_lang);
        let style_hint = if self.manga_mode {
            let sfx_rule = if self.translate_sfx {
                "Adapt comic sound effects (SFX) naturally into the target language."
            } else {
                "If an item is purely a standalone background sound effect (SFX), keep it concise or leave it as-is."
            };
            format!(
                "You are translating speech bubbles and narration from a single Manga/Manhwa/Webtoon page in reading order. \
                 Use ALL bubbles in the array together as page-level conversational context to infer omitted Japanese/Korean subjects, pronouns, and character tone. \
                 Silently fix obvious OCR glitches (such as `l'm` -> `I'm`, `0`/`O` swaps, or split words) before translating. \
                 Keep translations natural, idiomatic, and concise so they fit cleanly inside speech bubbles. \
                 If a fragment is garbled/unreadable, do not hallucinate extra sentences—translate only what is clear. {sfx_rule}"
            )
        } else {
            "Preserve UI clarity, technical accuracy, and natural phrasing. Silently fix minor OCR typos before translating.".to_string()
        };

        let system = format!(
            "You are a professional, concise translator into {target_name}. {style_hint} \
             Return ONLY a valid JSON array of strings with the EXACT same length ({}) and order as the input array. \
             Do not include markdown code fences, explanations, or numbering.",
            texts.len()
        );

        let ctx = self.format_context_block();
        let glossary = self.format_glossary_block();
        let input_json = serde_json::to_string(texts).unwrap_or_else(|_| "[]".to_string());
        let mut user = String::new();
        if !glossary.is_empty() {
            user.push_str("Glossary (ALWAYS use these exact character names / terms, inflecting grammar naturally):\n");
            user.push_str(&glossary);
            user.push('\n');
        }
        if !ctx.is_empty() {
            user.push_str("Recent dialogue context (for pronoun/tone continuity only, do NOT re-translate):\n");
            user.push_str(&ctx);
            user.push('\n');
        }
        user.push_str(&format!(
            "Translate ONLY this JSON array of {} items into {target_name}:\n{input_json}",
            texts.len()
        ));
        (system, user)
    }

    fn translate_gemini(&self, texts: &[String]) -> Result<Vec<String>, TranslateError> {
        let api_key = self.api_key.as_deref().unwrap_or("");
        let model = if self.model.trim().is_empty() {
            "gemini-2.5-flash-lite"
        } else {
            self.model.trim()
        };
        let url = format!(
            "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
        );
        let (system, user) = self.build_llm_prompts(texts);

        let payload = json!({
            "system_instruction": { "parts": [{ "text": system }] },
            "contents": [{ "role": "user", "parts": [{ "text": user }] }],
            "generationConfig": {
                "temperature": 0.15,
                "responseMimeType": "application/json"
            }
        });

        // Pass API key strictly via `x-goog-api-key` header (never in URL query string).
        let payload_str = serde_json::to_string(&payload)
            .map_err(|e| TranslateError::Tokenizer(e.to_string()))?;
        let mut resp = self
            .agent
            .post(&url)
            .header("Content-Type", "application/json")
            .header("x-goog-api-key", api_key)
            .send(payload_str)
            .map_err(|e| TranslateError::DownloadFailed {
                url: "generativelanguage.googleapis.com".to_string(),
                reason: e.to_string(),
            })?;

        let body =
            resp.body_mut()
                .read_to_string()
                .map_err(|e| TranslateError::DownloadFailed {
                    url: "generativelanguage.googleapis.com".to_string(),
                    reason: e.to_string(),
                })?;

        let raw_text = extract_gemini_text(&body)?;
        parse_llm_json_array(&raw_text, texts.len())
    }

    fn translate_openai_compatible(&self, texts: &[String]) -> Result<Vec<String>, TranslateError> {
        let url = if !self.endpoint.trim().is_empty() {
            self.endpoint.trim().to_string()
        } else if self.provider == ByokProvider::Ollama {
            "http://localhost:11434/v1/chat/completions".to_string()
        } else {
            "https://api.openai.com/v1/chat/completions".to_string()
        };

        let model = if !self.model.trim().is_empty() {
            self.model.trim()
        } else if self.provider == ByokProvider::Ollama {
            "qwen2.5:3b"
        } else {
            "gpt-4o-mini"
        };

        let (system, user) = self.build_llm_prompts(texts);
        let payload = json!({
            "model": model,
            "temperature": 0.15,
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user }
            ]
        });

        let payload_str = serde_json::to_string(&payload)
            .map_err(|e| TranslateError::Tokenizer(e.to_string()))?;
        let mut req = self
            .agent
            .post(&url)
            .header("Content-Type", "application/json");
        if let Some(ref key) = self.api_key
            && !key.trim().is_empty()
        {
            req = req.header("Authorization", &format!("Bearer {}", key.trim()));
        }

        let mut resp = req
            .send(payload_str)
            .map_err(|e| TranslateError::DownloadFailed {
                url: url.clone(),
                reason: e.to_string(),
            })?;

        let body =
            resp.body_mut()
                .read_to_string()
                .map_err(|e| TranslateError::DownloadFailed {
                    url,
                    reason: e.to_string(),
                })?;

        let raw_text = extract_openai_text(&body)?;
        parse_llm_json_array(&raw_text, texts.len())
    }
}

impl Translator for ContextAwareByokTranslator {
    fn model_name(&self) -> &str {
        &self.label
    }

    fn translate_one(&self, text: &str) -> Result<String, TranslateError> {
        let batch = self.translate_batch(&[text.to_string()])?;
        Ok(batch.into_iter().next().unwrap_or_default())
    }

    fn translate_batch(&self, texts: &[String]) -> Result<Vec<String>, TranslateError> {
        if texts.is_empty() {
            return Ok(Vec::new());
        }

        // Bound LLM batch size to 16 bubbles per call so dense 30+ bubble manga pages preserve
        // page context without causing small local Ollama / fast cloud LLMs to drift JSON array length.
        let max_chunk = match self.provider {
            ByokProvider::DeeplFree | ByokProvider::DeeplPro => 50,
            ByokProvider::Ollama => 12,
            ByokProvider::Gemini | ByokProvider::OpenAiCompatible => 16,
        };

        let mut all_translated = Vec::with_capacity(texts.len());
        for chunk in texts.chunks(max_chunk) {
            let translated = match self.provider {
                ByokProvider::DeeplFree | ByokProvider::DeeplPro => self.translate_deepl(chunk)?,
                ByokProvider::Gemini => self.translate_gemini(chunk)?,
                ByokProvider::OpenAiCompatible | ByokProvider::Ollama => {
                    self.translate_openai_compatible(chunk)?
                }
            };

            let pairs: Vec<(String, String)> = chunk
                .iter()
                .cloned()
                .zip(translated.iter().cloned())
                .collect();
            self.record_history(&pairs);
            all_translated.extend(translated);
        }
        Ok(all_translated)
    }
}

fn to_deepl_source(code: &str) -> String {
    match code.to_ascii_lowercase().as_str() {
        "zh-cn" | "zh-tw" => "ZH".to_string(),
        other => other
            .split('-')
            .next()
            .unwrap_or(other)
            .to_ascii_uppercase(),
    }
}

fn to_deepl_target(code: &str) -> String {
    match code.to_ascii_lowercase().as_str() {
        "en" => "EN-US".to_string(),
        "pt" => "PT-BR".to_string(),
        "zh-cn" => "ZH-HANS".to_string(),
        "zh-tw" => "ZH-HANT".to_string(),
        other => other
            .split('-')
            .next()
            .unwrap_or(other)
            .to_ascii_uppercase(),
    }
}

fn parse_deepl_response(body: &str, expected: usize) -> Result<Vec<String>, TranslateError> {
    let val: Value = serde_json::from_str(body)
        .map_err(|e| TranslateError::Tokenizer(format!("invalid DeepL JSON: {e}")))?;
    let arr = val
        .get("translations")
        .and_then(Value::as_array)
        .ok_or_else(|| TranslateError::Tokenizer("missing DeepL `translations` array".into()))?;
    let mut out = Vec::with_capacity(expected);
    for item in arr {
        let text = item
            .get("text")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .trim()
            .to_string();
        out.push(text);
    }
    if out.len() != expected {
        return Err(TranslateError::Tokenizer(format!(
            "DeepL returned {} items, expected {expected}",
            out.len()
        )));
    }
    Ok(out)
}

fn extract_gemini_text(body: &str) -> Result<String, TranslateError> {
    let val: Value = serde_json::from_str(body)
        .map_err(|e| TranslateError::Tokenizer(format!("invalid Gemini JSON: {e}")))?;
    val.pointer("/candidates/0/content/parts/0/text")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| TranslateError::Tokenizer("missing Gemini candidate text".into()))
}

fn extract_openai_text(body: &str) -> Result<String, TranslateError> {
    let val: Value = serde_json::from_str(body)
        .map_err(|e| TranslateError::Tokenizer(format!("invalid OpenAI JSON: {e}")))?;
    val.pointer("/choices/0/message/content")
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| TranslateError::Tokenizer("missing OpenAI message content".into()))
}

fn parse_llm_json_array(raw: &str, expected: usize) -> Result<Vec<String>, TranslateError> {
    let cleaned = raw
        .trim()
        .trim_start_matches("```json")
        .trim_start_matches("```")
        .trim_end_matches("```")
        .trim();

    let extract_from_value = |val: &Value| -> Option<Vec<String>> {
        let arr = val.as_array().or_else(|| {
            val.as_object().and_then(|obj| {
                ["translations", "results", "items", "output", "data"]
                    .iter()
                    .find_map(|k| obj.get(*k).and_then(Value::as_array))
            })
        })?;
        if arr.len() != expected {
            return None;
        }
        let mut out = Vec::with_capacity(expected);
        for item in arr {
            if let Some(s) = item.as_str() {
                out.push(s.trim().to_string());
            } else {
                let obj = item.as_object()?;
                let s = ["text", "translation", "translated", "output", "value"]
                    .iter()
                    .find_map(|k| obj.get(*k).and_then(Value::as_str))?;
                out.push(s.trim().to_string());
            }
        }
        Some(out)
    };

    if let Ok(val) = serde_json::from_str::<Value>(cleaned)
        && let Some(parsed) = extract_from_value(&val)
    {
        return Ok(parsed);
    }

    // Locate outer JSON array or object boundaries in case an LLM added brief prose.
    if let (Some(s), Some(e)) = (cleaned.find('['), cleaned.rfind(']'))
        && s < e
        && let Ok(val) = serde_json::from_str::<Value>(&cleaned[s..=e])
        && let Some(parsed) = extract_from_value(&val)
    {
        return Ok(parsed);
    }
    if let (Some(s), Some(e)) = (cleaned.find('{'), cleaned.rfind('}'))
        && s < e
        && let Ok(val) = serde_json::from_str::<Value>(&cleaned[s..=e])
        && let Some(parsed) = extract_from_value(&val)
    {
        return Ok(parsed);
    }

    if expected == 1 {
        return Ok(vec![cleaned.trim_matches('"').to_string()]);
    }

    Err(TranslateError::Tokenizer(format!(
        "LLM output did not match expected JSON array of length {expected}"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn masks_secret_keys_safely() {
        assert_eq!(mask_secret_hint("sk-1234567890abcd"), "••••abcd");
        assert_eq!(mask_secret_hint("abc"), "••••");
    }

    #[test]
    fn parses_deepl_and_llm_json_responses() {
        let deepl = r#"{"translations":[{"text":"Merhaba"},{"text":"Dünya"}]}"#;
        assert_eq!(
            parse_deepl_response(deepl, 2).unwrap(),
            vec!["Merhaba".to_string(), "Dünya".to_string()]
        );

        let llm = "```json\n[\"Oraya gitme!\", \"Seni koruyacağım.\"]\n```";
        assert_eq!(
            parse_llm_json_array(llm, 2).unwrap(),
            vec!["Oraya gitme!".to_string(), "Seni koruyacağım.".to_string()]
        );

        let llm_wrapped = r#"{"translations":[{"id":0,"text":"Dur!"},{"id":1,"text":"Kaç!"}]}"#;
        assert_eq!(
            parse_llm_json_array(llm_wrapped, 2).unwrap(),
            vec!["Dur!".to_string(), "Kaç!".to_string()]
        );
    }

    #[test]
    fn maintains_bounded_rolling_context_window() {
        let tr = ContextAwareByokTranslator::new(
            ByokProvider::Ollama,
            None,
            "http://localhost:11434/v1/chat/completions".to_string(),
            "qwen2.5:3b".to_string(),
            "ja".to_string(),
            "tr".to_string(),
            true,
            2,
        )
        .unwrap();

        tr.record_history(&[
            ("お前は誰だ".into(), "Sen kimsin?".into()),
            ("逃げろ".into(), "Kaç!".into()),
            ("待って".into(), "Bekle!".into()),
        ]);
        let ctx = tr.format_context_block();
        assert!(!ctx.contains("お前は誰だ"));
        assert!(ctx.contains("逃げろ => Kaç!"));
        assert!(ctx.contains("待って => Bekle!"));
    }
}
