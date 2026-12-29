use std::collections::HashMap;
use std::path::Path;

use tokenizers::pipeline::Tokenizer;

use super::VocabMaps;
use crate::error::TranslateError;

/// Pure-Rust SentencePiece Unigram Viterbi tokenizer loaded directly from `source.spm` protobuf
/// with exact `▁` prefixing, whitespace collapsing, and `<0xXX>` UTF-8 byte fallback.
pub(super) struct SpmUnigramTokenizer {
    pub(super) pieces: HashMap<String, (i64, f32)>,
    pub(super) byte_ids: [i64; 256],
    pub(super) has_byte_fallback: bool,
    pub(super) unk_id: i64,
    pub(super) max_piece_bytes: usize,
}

impl SpmUnigramTokenizer {
    pub(super) fn from_spm_and_vocab(
        spm_path: &Path,
        src_vocab: &HashMap<String, i64>,
        unk_id: i64,
    ) -> Result<Self, TranslateError> {
        let bytes = std::fs::read(spm_path)?;
        let parsed = parse_sentencepiece_proto(&bytes)?;
        let mut pieces = HashMap::with_capacity(parsed.len());
        let mut byte_ids = [-1i64; 256];
        let mut has_byte_fallback = false;
        let mut max_piece_bytes = 1usize;

        for (idx, (piece, score, ptype)) in parsed.into_iter().enumerate() {
            let model_id = if src_vocab.is_empty() {
                idx as i64
            } else if let Some(&id) = src_vocab.get(&piece) {
                id
            } else {
                continue;
            };
            if ptype == 6
                && let Some(b) = parse_byte_piece(&piece)
            {
                byte_ids[b as usize] = model_id;
                has_byte_fallback = true;
                continue;
            }
            // Type 1 = NORMAL, Type 4 = USER_DEFINED (exclude CONTROL/UNKNOWN/UNUSED).
            if (ptype == 1 || ptype == 4) && !piece.is_empty() {
                max_piece_bytes = max_piece_bytes.max(piece.len());
                pieces.insert(piece, (model_id, score));
            }
        }

        pieces.shrink_to_fit();
        Ok(Self {
            pieces,
            byte_ids,
            has_byte_fallback,
            unk_id,
            max_piece_bytes: max_piece_bytes.min(64),
        })
    }

    pub(super) fn encode(&self, text: &str, eos_id: i64) -> Vec<i64> {
        // Normalize typographic quotes, dashes, ellipsis, PDF ligatures, fullwidth ASCII, and
        // zero-width characters before SentencePiece `nmt_nfkc` normalizer.
        let mut norm = String::with_capacity(text.len() + 8);
        let mut in_ws = false;
        let mut has_any = false;
        let mut push_piece_char = |c: char| {
            if c.is_whitespace() {
                if has_any {
                    in_ws = true;
                }
            } else {
                if !has_any {
                    norm.push('\u{2581}');
                    has_any = true;
                } else if in_ws {
                    norm.push('\u{2581}');
                    in_ws = false;
                }
                norm.push(c);
            }
        };
        for ch in text.chars() {
            match ch {
                '\u{200B}' | '\u{00AD}' | '\u{FEFF}' | '♪' | '♫' | '♥' | '♡' | '★' | '☆' => {}
                '\u{2019}' | '\u{2018}' | '\u{02BC}' => push_piece_char('\''),
                '\u{201C}' | '\u{201D}' | '「' | '」' | '『' | '』' => push_piece_char('"'),
                '【' | '〔' => push_piece_char('['),
                '】' | '〕' => push_piece_char(']'),
                '〜' | '～' => push_piece_char('~'),
                '・' => push_piece_char(' '),
                '‼' => {
                    push_piece_char('!');
                    push_piece_char('!');
                }
                '⁉' => {
                    push_piece_char('!');
                    push_piece_char('?');
                }
                '⁈' => {
                    push_piece_char('?');
                    push_piece_char('!');
                }
                '\u{2011}' | '\u{2212}' => push_piece_char('-'),
                '\u{2026}' => {
                    push_piece_char('.');
                    push_piece_char('.');
                    push_piece_char('.');
                }
                '\u{2014}' | '\u{2013}' => {
                    push_piece_char(' ');
                    push_piece_char('-');
                    push_piece_char(' ');
                }
                '\u{FB00}' => {
                    push_piece_char('f');
                    push_piece_char('f');
                }
                '\u{FB01}' => {
                    push_piece_char('f');
                    push_piece_char('i');
                }
                '\u{FB02}' => {
                    push_piece_char('f');
                    push_piece_char('l');
                }
                '\u{FB03}' => {
                    push_piece_char('f');
                    push_piece_char('f');
                    push_piece_char('i');
                }
                '\u{FB04}' => {
                    push_piece_char('f');
                    push_piece_char('f');
                    push_piece_char('l');
                }
                '\u{FF01}'..='\u{FF5E}' => {
                    if let Some(ascii) = char::from_u32(ch as u32 - 0xFEE0) {
                        push_piece_char(ascii);
                    }
                }
                other => push_piece_char(other),
            }
        }
        if norm.is_empty() {
            return Vec::new();
        }

        let n = norm.len();
        let mut boundaries: Vec<usize> = norm.char_indices().map(|(i, _)| i).collect();
        boundaries.push(n);

        // Viterbi DP maximizing cumulative Unigram log-probability.
        let mut dp = vec![f32::NEG_INFINITY; n + 1];
        let mut back: Vec<(usize, Option<i64>)> = vec![(0, None); n + 1];
        dp[0] = 0.0;

        for (bi, &start) in boundaries[..boundaries.len() - 1].iter().enumerate() {
            let base_score = dp[start];
            if !base_score.is_finite() {
                continue;
            }
            let mut matched_any = false;
            for &end in &boundaries[bi + 1..] {
                if end - start > self.max_piece_bytes {
                    break;
                }
                if let Some(&(id, score)) = self.pieces.get(&norm[start..end]) {
                    let cand = base_score + score;
                    if cand > dp[end] {
                        dp[end] = cand;
                        back[end] = (start, Some(id));
                    }
                    matched_any = true;
                }
            }
            // Byte fallback (or `<unk>`) for unseen Unicode characters.
            let next = boundaries[bi + 1];
            let fallback_score = base_score - if matched_any { 100.0 } else { 20.0 };
            if fallback_score > dp[next] {
                dp[next] = fallback_score;
                back[next] = (start, None);
            }
        }

        // Backtrack spans from `n` to `0`.
        let mut spans: Vec<(usize, usize, Option<i64>)> = Vec::with_capacity(boundaries.len());
        let mut cur = n;
        while cur > 0 {
            let (prev, opt_id) = back[cur];
            if prev >= cur {
                break;
            }
            spans.push((prev, cur, opt_id));
            cur = prev;
        }
        spans.reverse();

        let mut ids: Vec<i64> = Vec::with_capacity(spans.len() + 2);
        for (s, e, opt_id) in spans {
            if let Some(id) = opt_id {
                ids.push(id);
            } else if self.has_byte_fallback {
                for &b in &norm.as_bytes()[s..e] {
                    let bid = self.byte_ids[b as usize];
                    ids.push(if bid >= 0 { bid } else { self.unk_id });
                }
            } else {
                // Without `<0xXX>` byte-fallback pieces, emit a single `<unk>` per unknown char
                // instead of 3-4 consecutive `<unk>` tokens that trigger decoder stalls.
                ids.push(self.unk_id);
            }
        }
        if ids.is_empty() {
            return Vec::new();
        }
        if ids.len() > 255 {
            ids.truncate(255);
        }
        ids.push(eos_id);
        ids
    }
}

pub(super) enum SourceTokenizer {
    SpmUnigram(Box<SpmUnigramTokenizer>),
    HfTokenizer {
        tokenizer: Tokenizer,
        piece_to_model_id: HashMap<String, i64>,
        unk_token_id: i64,
    },
}


/// Cleans SentencePiece detokenization artifacts cleanly per target script:
/// - For Chinese (`zh`) and Japanese (`ja`), removes spurious ASCII spaces between CJK/Kana
///   characters and before fullwidth punctuation while preserving spaces between embedded Latin words.
/// - For Korean (`ko`), Arabic (`ar`), and Latin/Cyrillic/Indic targets, collapses double spaces
///   without disturbing RTL bidi characters or word spacing.
pub(super) fn postprocess_decoded_text(raw: &str, target_lang: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if target_lang == "zh" || target_lang == "ja" {
        return clean_cjk_spacing(trimmed);
    }
    let mut out = String::with_capacity(trimmed.len());
    let mut prev_space = false;
    for ch in trimmed.chars() {
        if ch == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    out
}

#[inline]
fn is_cjk_or_kana_or_fw_punct(ch: char) -> bool {
    let cp = ch as u32;
    matches!(
        cp,
        0x3000..=0x303F // CJK symbols and punctuation
            | 0x3040..=0x30FF // Hiragana + Katakana
            | 0x3400..=0x4DBF // CJK Unified Ext A
            | 0x4E00..=0x9FFF // CJK Unified Ideographs
            | 0xFF01..=0xFF60 // Fullwidth punctuation/forms
    )
}

fn clean_cjk_spacing(text: &str) -> String {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    for i in 0..chars.len() {
        let ch = chars[i];
        if ch == ' ' {
            let prev = if i > 0 { Some(chars[i - 1]) } else { None };
            let next = chars.get(i + 1).copied();
            if let (Some(p), Some(n)) = (prev, next)
                && (is_cjk_or_kana_or_fw_punct(p) || is_cjk_or_kana_or_fw_punct(n))
            {
                // Preserve a single space when separating an ASCII/Latin word from CJK?
                // In standard Chinese/Japanese prose, no space is inserted around CJK punctuation
                // or between adjacent CJK/Kana characters.
                if is_cjk_or_kana_or_fw_punct(p) && is_cjk_or_kana_or_fw_punct(n) {
                    continue;
                }
                if matches!(
                    n,
                    '。' | '、' | '，' | '！' | '？' | '：' | '；' | '」' | '』' | '）'
                ) {
                    continue;
                }
                if matches!(p, '「' | '『' | '（') {
                    continue;
                }
            }
            if out.ends_with(' ') {
                continue;
            }
        }
        out.push(ch);
    }
    out.trim().to_string()
}


/// Breaks 1-gram (6x) and 2..=4-gram (3x) consecutive decoder repetition loops cleanly.
#[inline]
pub(super) fn has_trailing_ngram_repetition(tokens: &[u32]) -> bool {
    let n = tokens.len();
    if n >= 6 && tokens[n - 6..].iter().all(|&t| t == tokens[n - 1]) {
        return true;
    }
    for gram in 2..=4 {
        if n >= gram * 3 {
            let a = &tokens[n - gram..];
            let b = &tokens[n - gram * 2..n - gram];
            let c = &tokens[n - gram * 3..n - gram * 2];
            if a == b && b == c {
                return true;
            }
        }
    }
    false
}

/// Strips duplicated trailing n-grams down to a single clean occurrence when a decoder
/// repetition loop triggers, preventing garbled `"ve ve ve ve ve ve"` tails in the overlay.
pub(super) fn trim_trailing_ngram_repetition(tokens: &mut Vec<u32>) {
    let n = tokens.len();
    if n >= 6 && tokens[n - 6..].iter().all(|&t| t == tokens[n - 1]) {
        let rep = tokens[n - 1];
        let mut keep = n;
        while keep > 1 && tokens[keep - 1] == rep && tokens[keep - 2] == rep {
            keep -= 1;
        }
        tokens.truncate(keep);
        return;
    }
    for gram in 2..=4 {
        let len = tokens.len();
        if len >= gram * 3 {
            let a = &tokens[len - gram..];
            let b = &tokens[len - gram * 2..len - gram];
            let c = &tokens[len - gram * 3..len - gram * 2];
            if a == b && b == c {
                tokens.truncate(len - gram * 2);
                return;
            }
        }
    }
}

/// Splits long multi-sentence paragraphs into clean sentence-sized chunks (`<= max_chars` Unicode
/// chars) preserving common English abbreviations (`Mr.`, `Mrs.`, `Dr.`, `St.`, `vs.`, `No.`,
/// `Vol.`, `Ch.`, `Fig.`, `Inc.`, `Ltd.`) and mid-sentence ellipsis (`"I... didn't know!"`).
pub fn split_text_for_nmt(text: &str, max_chars: usize) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    let limit = max_chars.max(60);
    if trimmed.chars().count() <= limit {
        return vec![trimmed.to_string()];
    }

    // Step 1: Split into individual sentences on ASCII (`. `, `! `, `? `, `; `) and Unicode
    // CJK/Arabic terminators (`。`, `！`, `？`, `؟`), preserving abbreviations & mid-sentence `...`.
    let mut sentences: Vec<&str> = Vec::new();
    let mut start = 0usize;
    let mut iter = trimmed.char_indices().peekable();
    while let Some((i, ch)) = iter.next() {
        let is_ascii_term = matches!(ch, '.' | '!' | '?' | ';');
        let is_unicode_term = matches!(ch, '。' | '！' | '？' | '؟');
        if is_ascii_term || is_unicode_term {
            let mut end = i + ch.len_utf8();
            let mut dot_run = usize::from(ch == '.');
            while let Some(&(ni, nch)) = iter.peek() {
                if ch == '.' && nch == '.' {
                    end = ni + nch.len_utf8();
                    dot_run += 1;
                    iter.next();
                } else if matches!(nch, '"' | '\'' | ')' | ']' | '」' | '』' | '）') {
                    end = ni + nch.len_utf8();
                    iter.next();
                } else {
                    break;
                }
            }
            let next_is_ws = iter.peek().is_some_and(|&(_, c)| c.is_whitespace());
            let is_abbrev = ch == '.' && dot_run == 1 && ends_with_common_abbrev(&trimmed[start..=i]);
            // Preserve mid-sentence ellipsis (`"I... didn't know"`) when followed by lowercase.
            let mid_sentence_ellipsis = dot_run >= 2
                && trimmed[end..]
                    .trim_start()
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_lowercase());
            if (is_unicode_term || next_is_ws) && !is_abbrev && !mid_sentence_ellipsis {
                let seg = trimmed[start..end].trim();
                if !seg.is_empty() {
                    sentences.push(seg);
                }
                while let Some(&(_, c)) = iter.peek() {
                    if c.is_whitespace() {
                        iter.next();
                    } else {
                        break;
                    }
                }
                start = iter.peek().map_or(trimmed.len(), |&(ni, _)| ni);
            }
        }
    }
    if start < trimmed.len() {
        let tail = trimmed[start..].trim();
        if !tail.is_empty() {
            sentences.push(tail);
        }
    }

    // Step 2: Pack consecutive short sentences up to `limit` Unicode chars, and split any overly
    // long single sentence cleanly on clause punctuation (`,`, `:`, `—`) or whitespace.
    let mut out: Vec<String> = Vec::new();
    let mut current = String::new();
    let mut current_chars = 0usize;
    for sent in sentences {
        let sent_chars = sent.chars().count();
        if sent_chars > limit {
            if !current.is_empty() {
                out.push(std::mem::take(&mut current));
                current_chars = 0;
            }
            out.extend(split_long_clause(sent, limit));
            continue;
        }
        if !current.is_empty() && current_chars + 1 + sent_chars > limit {
            out.push(std::mem::take(&mut current));
            current_chars = 0;
        }
        if !current.is_empty() {
            current.push(' ');
            current_chars += 1;
        }
        current.push_str(sent);
        current_chars += sent_chars;
    }
    if !current.is_empty() {
        out.push(current);
    }
    out
}

/// Splits an already encoded source sequence without losing content and puts an EOS marker on
/// each independent Firefox Bergamot inference. The model is recurrent and accepts one sequence
/// per call, so bounded token chunks prevent long paragraph tails from monopolizing the worker.
pub(super) fn split_source_ids_with_eos(ids: &[i64], max_tokens: usize, eos: i64) -> Vec<Vec<i64>> {
    let cap = max_tokens.max(2);
    if ids.len() <= cap {
        return vec![ids.to_vec()];
    }
    let content = ids.strip_suffix(&[eos]).unwrap_or(ids);
    let content_cap = cap - 1;
    let mut chunks: Vec<Vec<i64>> = content
        .chunks(content_cap)
        .map(|part| {
            let mut chunk = Vec::with_capacity(part.len() + 1);
            chunk.extend_from_slice(part);
            chunk.push(eos);
            chunk
        })
        .collect();
    if chunks.is_empty() {
        chunks.push(vec![eos]);
    }
    chunks
}

fn ends_with_common_abbrev(seg: &str) -> bool {
    const ABBREVS: &[&str] = &[
        "Mr.", "Mrs.", "Ms.", "Dr.", "Prof.", "St.", "Jr.", "Sr.", "vs.", "etc.", "e.g.", "i.e.",
        "U.S.", "U.K.", "No.", "Vol.", "Ch.", "Fig.", "Inc.", "Ltd.",
    ];
    ABBREVS.iter().any(|a| seg.ends_with(a))
}

fn split_long_clause(sent: &str, limit: usize) -> Vec<String> {
    let mut parts = Vec::new();
    let mut rest = sent.trim();
    while rest.len() > limit {
        // Find a safe char boundary <= limit.
        let mut bound = limit.min(rest.len());
        while bound > 0 && !rest.is_char_boundary(bound) {
            bound -= 1;
        }
        let window = &rest[..bound];
        let cut = window
            .rfind([',', ':', ';'])
            .filter(|&idx| idx >= limit / 3)
            .map(|idx| idx + 1)
            .or_else(|| window.rfind(|c: char| c.is_whitespace()))
            .filter(|&idx| idx > 0)
            .unwrap_or(bound);
        let piece = rest[..cut].trim();
        if !piece.is_empty() {
            parts.push(piece.to_string());
        }
        rest = rest[cut..].trim();
    }
    if !rest.is_empty() {
        parts.push(rest.to_string());
    }
    parts
}

/// Parses a `<0xHH>` SentencePiece byte-fallback token into its raw byte value.
#[inline]
pub(super) fn parse_byte_piece(piece: &str) -> Option<u8> {
    let b = piece.as_bytes();
    if b.len() == 6 && b[0] == b'<' && b[1] == b'0' && b[2] == b'x' && b[5] == b'>' {
        u8::from_str_radix(&piece[3..5], 16).ok()
    } else {
        None
    }
}

pub(super) fn parse_yml_usize(yml: &str, key: &str) -> Option<usize> {
    for line in yml.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix(key)
            && let Some(val) = rest.trim_start().strip_prefix(':')
        {
            return val.trim().parse::<usize>().ok();
        }
    }
    None
}

fn read_pb_varint(buf: &[u8], pos: &mut usize) -> Option<u64> {
    let mut result = 0u64;
    let mut shift = 0u32;
    while *pos < buf.len() && shift < 64 {
        let b = buf[*pos];
        *pos += 1;
        result |= u64::from(b & 0x7F) << shift;
        if (b & 0x80) == 0 {
            return Some(result);
        }
        shift += 7;
    }
    None
}

/// Zero-dependency wire-format parser extracting `(piece, score, type)` entries from a
/// SentencePiece `ModelProto` (`.spm`) binary file.
pub(super) fn parse_sentencepiece_proto(buf: &[u8]) -> Result<Vec<(String, f32, u32)>, TranslateError> {
    let mut out = Vec::with_capacity(32_000);
    let mut pos = 0usize;
    while pos < buf.len() {
        let tag = read_pb_varint(buf, &mut pos)
            .ok_or_else(|| TranslateError::Tokenizer("truncated .spm protobuf tag".into()))?;
        let field_num = tag >> 3;
        let wire_type = tag & 7;
        match wire_type {
            0 => {
                let _ = read_pb_varint(buf, &mut pos);
            }
            1 => {
                pos = pos.saturating_add(8);
            }
            2 => {
                let len = read_pb_varint(buf, &mut pos)
                    .and_then(|n| usize::try_from(n).ok())
                    .ok_or_else(|| {
                        TranslateError::Tokenizer("invalid .spm length-delimited field".into())
                    })?;
                let end = pos
                    .checked_add(len)
                    .filter(|&e| e <= buf.len())
                    .ok_or_else(|| {
                        TranslateError::Tokenizer("out-of-bounds .spm submessage".into())
                    })?;
                if field_num == 1 {
                    let sub = &buf[pos..end];
                    let mut sp = 0usize;
                    let mut piece = String::new();
                    let mut score = 0.0f32;
                    let mut ptype = 1u32;
                    while sp < sub.len() {
                        let Some(stag) = read_pb_varint(sub, &mut sp) else {
                            break;
                        };
                        let sfn = stag >> 3;
                        let swt = stag & 7;
                        match swt {
                            0 => {
                                let v = read_pb_varint(sub, &mut sp).unwrap_or(1);
                                if sfn == 3 {
                                    ptype = v as u32;
                                }
                            }
                            1 => sp = sp.saturating_add(8),
                            2 => {
                                let slen = read_pb_varint(sub, &mut sp)
                                    .and_then(|n| usize::try_from(n).ok())
                                    .unwrap_or(0);
                                if let Some(send) = sp.checked_add(slen).filter(|&e| e <= sub.len())
                                {
                                    if sfn == 1 {
                                        piece =
                                            String::from_utf8_lossy(&sub[sp..send]).into_owned();
                                    }
                                    sp = send;
                                } else {
                                    break;
                                }
                            }
                            5 => {
                                if let Some(send) = sp.checked_add(4).filter(|&e| e <= sub.len()) {
                                    if sfn == 2 {
                                        score = f32::from_le_bytes([
                                            sub[sp],
                                            sub[sp + 1],
                                            sub[sp + 2],
                                            sub[sp + 3],
                                        ]);
                                    }
                                    sp = send;
                                } else {
                                    break;
                                }
                            }
                            _ => break,
                        }
                    }
                    out.push((piece, score, ptype));
                }
                pos = end;
            }
            5 => {
                pos = pos.saturating_add(4);
            }
            _ => {
                return Err(TranslateError::Tokenizer(format!(
                    "unsupported .spm wire type {wire_type}"
                )));
            }
        }
    }
    Ok(out)
}

/// Branchless split-slice argmax skipping `pad_id`, enabling LLVM AVX2/NEON vectorization.
#[inline]
pub(crate) fn greedy_argmax_excluding(logits: &[f32], pad_id: i64, fallback_id: i64) -> i64 {
    let mut best_id = fallback_id;
    let mut best_val = f32::NEG_INFINITY;
    let pad_idx = usize::try_from(pad_id).ok().filter(|&p| p < logits.len());

    let scan = |slice: &[f32], base: usize, best_val: &mut f32, best_id: &mut i64| {
        for (offset, &val) in slice.iter().enumerate() {
            if val > *best_val {
                *best_val = val;
                *best_id = (base + offset) as i64;
            }
        }
    };

    if let Some(p) = pad_idx {
        scan(&logits[..p], 0, &mut best_val, &mut best_id);
        scan(&logits[p + 1..], p + 1, &mut best_val, &mut best_id);
    } else {
        scan(logits, 0, &mut best_val, &mut best_id);
    }
    best_id
}

/// Sorts encoded sequence indices by token length and packs them into micro-batches of at most
/// `max_batch` items while bounding padding ratio (`max_len <= min_len * max_ratio`).
pub(crate) fn group_length_sorted_batches<T>(
    items: &[(usize, Vec<T>)],
    max_batch: usize,
    max_ratio: f32,
) -> Vec<Vec<usize>> {
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by_key(|&i| items[i].1.len());

    let cap = max_batch.max(1);
    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut current: Vec<usize> = Vec::with_capacity(cap);
    let mut cur_min_len = 0usize;

    for idx in order {
        let len = items[idx].1.len().max(1);
        let effective_min = cur_min_len.max(6);
        let exceeds_ratio =
            !current.is_empty() && (len as f32) > (effective_min as f32) * max_ratio;
        if current.len() >= cap || exceeds_ratio {
            groups.push(std::mem::take(&mut current));
            cur_min_len = len;
        } else if current.is_empty() {
            cur_min_len = len;
        }
        current.push(idx);
    }
    if !current.is_empty() {
        groups.push(current);
    }
    groups
}


/// Loads `vocab.json` into a compact `piece -> model_id` map without cloning an unused reverse table.
pub(super) fn load_piece_to_id(path: &Path) -> Result<(HashMap<String, i64>, i64), TranslateError> {
    let raw = std::fs::read_to_string(path)?;
    let parsed: HashMap<String, usize> = serde_json::from_str(&raw)
        .map_err(|e| TranslateError::Tokenizer(format!("invalid vocab.json: {e}")))?;
    let mut piece_to_id = HashMap::with_capacity(parsed.len());
    for (piece, id) in parsed {
        piece_to_id.insert(piece, id as i64);
    }
    let unk_id = piece_to_id.get("<unk>").copied().unwrap_or(1);
    Ok((piece_to_id, unk_id))
}

/// Loads `target_vocab.json` into a single `id -> piece` table plus `(eos_id, pad_id)` without
/// keeping a duplicate forward HashMap in RAM.
pub(super) fn load_target_vocab_compact(path: &Path) -> Result<(Vec<String>, i64, i64), TranslateError> {
    let raw = std::fs::read_to_string(path)?;
    let parsed: HashMap<String, usize> = serde_json::from_str(&raw)
        .map_err(|e| TranslateError::Tokenizer(format!("invalid target_vocab.json: {e}")))?;
    let max_id = parsed.values().copied().max().unwrap_or(0);
    let mut id_to_piece = vec![String::new(); max_id + 1];
    let mut eos_id = 0i64;
    let mut pad_id = 32_000i64;
    for (piece, id) in parsed {
        if piece == "</s>" {
            eos_id = id as i64;
        } else if piece == "<pad>" {
            pad_id = id as i64;
        }
        if id < id_to_piece.len() {
            id_to_piece[id] = piece;
        }
    }
    Ok((id_to_piece, eos_id, pad_id))
}

/// Loads `vocab.json` or `target_vocab.json` (`piece -> true ONNX model ID`) into O(1) lookup tables.
pub(super) fn load_vocab_maps(path: &Path) -> Result<VocabMaps, TranslateError> {
    let raw = std::fs::read_to_string(path)?;
    let parsed: HashMap<String, usize> = serde_json::from_str(&raw)
        .map_err(|e| TranslateError::Tokenizer(format!("invalid vocab.json: {e}")))?;
    let max_id = parsed.values().copied().max().unwrap_or(0);
    let mut id_to_piece = vec![String::new(); max_id + 1];
    let mut piece_to_id = HashMap::with_capacity(parsed.len());

    for (piece, id) in parsed {
        if id < id_to_piece.len() {
            id_to_piece[id] = piece.clone();
        }
        piece_to_id.insert(piece, id as i64);
    }

    let unk_id = piece_to_id.get("<unk>").copied().unwrap_or(1);
    Ok(VocabMaps {
        piece_to_model_id: piece_to_id,
        model_id_to_piece: id_to_piece,
        unk_token_id: unk_id,
    })
}

/// Loads a Hugging Face Marian `tokenizer.json`, stripping legacy no-op
/// `{"type": "Precompiled", "precompiled_charsmap": null}` normalizer entries
/// without disturbing Unigram vocabulary float precision.
pub(super) fn load_marian_tokenizer(path: &Path) -> Result<Tokenizer, TranslateError> {
    if let Ok(tok) = tokenizers::from_json_file(path) {
        return Ok(tok);
    }

    let raw = std::fs::read_to_string(path)?;
    let patched = strip_null_precompiled_normalizer(&raw);
    let canonical = tokenizers::canonicalize_str(&patched)
        .map_err(|e| TranslateError::Tokenizer(e.to_string()))?;
    tokenizers::from_json(&canonical).map_err(|e| TranslateError::Tokenizer(e.to_string()))
}

pub(super) fn strip_null_precompiled_normalizer(json: &str) -> String {
    let Some(key_pos) = json.find("\"normalizer\"") else {
        return json.to_string();
    };
    let rest = &json[key_pos..];
    let Some(brace_rel) = rest.find('{') else {
        return json.to_string();
    };
    let start = key_pos + brace_rel;
    let mut depth = 0usize;
    let mut end = None;
    for (i, ch) in json[start..].char_indices() {
        match ch {
            '{' => depth += 1,
            '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    end = Some(start + i + 1);
                    break;
                }
            }
            _ => {}
        }
    }
    if let Some(end_idx) = end {
        let block = &json[start..end_idx];
        if block.contains("\"Precompiled\"") && block.contains("\"precompiled_charsmap\": null") {
            let mut out = String::with_capacity(json.len());
            out.push_str(&json[..start]);
            out.push_str("null");
            out.push_str(&json[end_idx..]);
            return out;
        }
    }
    json.to_string()
}

