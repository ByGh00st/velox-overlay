use global_hotkey::hotkey::{Code, HotKey, Modifiers};
use serde::{Deserialize, Serialize};
use std::collections::HashSet;

use crate::error::AppError;

/// User-customizable global hotkey bindings (persisted in `config.json`).
/// All defaults use conflict-free `Ctrl+Alt+*` combinations to avoid NVIDIA/AMD `Alt+R`
/// and standard application `Alt+Letter` menu accelerators.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HotkeyConfig {
    #[serde(default = "default_toggle")]
    pub toggle: String,
    #[serde(default = "default_region")]
    pub region: String,
    #[serde(default = "default_subtitle")]
    pub subtitle: String,
    #[serde(default = "default_audio")]
    pub audio: String,
    #[serde(default = "default_pause")]
    pub pause: String,
    #[serde(default = "default_rescan")]
    pub rescan: String,
    #[serde(default = "default_quit")]
    pub quit: String,
    #[serde(default = "default_hard_shutdown")]
    pub hard_shutdown: String,
}

impl Default for HotkeyConfig {
    fn default() -> Self {
        Self {
            toggle: default_toggle(),
            region: default_region(),
            subtitle: default_subtitle(),
            audio: default_audio(),
            pause: default_pause(),
            rescan: default_rescan(),
            quit: default_quit(),
            hard_shutdown: default_hard_shutdown(),
        }
    }
}

impl HotkeyConfig {
    /// Normalizes every binding and reverts any invalid string safely to its conflict-free default.
    pub fn sanitize(&mut self) {
        let defs = Self::default();
        let defaults = [
            defs.toggle.as_str(),
            defs.region.as_str(),
            defs.subtitle.as_str(),
            defs.audio.as_str(),
            defs.pause.as_str(),
            defs.rescan.as_str(),
            defs.quit.as_str(),
            defs.hard_shutdown.as_str(),
        ];
        let mut used = HashSet::with_capacity(defaults.len());
        let bindings = [
            (&mut self.toggle, defaults[0]),
            (&mut self.region, defaults[1]),
            (&mut self.subtitle, defaults[2]),
            (&mut self.audio, defaults[3]),
            (&mut self.pause, defaults[4]),
            (&mut self.rescan, defaults[5]),
            (&mut self.quit, defaults[6]),
            (&mut self.hard_shutdown, defaults[7]),
        ];

        for (binding, fallback) in bindings {
            let normalized = normalize_hotkey_string(binding).ok();
            let candidate = normalized
                .filter(|key| !used.contains(key))
                .or_else(|| (!used.contains(fallback)).then(|| fallback.to_string()))
                .or_else(|| {
                    defaults
                        .iter()
                        .find(|key| !used.contains(**key))
                        .map(|key| (*key).to_string())
                });

            if let Some(key) = candidate {
                used.insert(key.clone());
                *binding = key;
            }
        }
    }
}

fn default_toggle() -> String {
    "Ctrl+Alt+T".to_string()
}
fn default_region() -> String {
    "Ctrl+Alt+S".to_string()
}
fn default_subtitle() -> String {
    "Ctrl+Alt+G".to_string()
}
fn default_audio() -> String {
    "Ctrl+Alt+A".to_string()
}
fn default_pause() -> String {
    "Ctrl+Alt+P".to_string()
}
fn default_rescan() -> String {
    "Ctrl+Alt+R".to_string()
}
fn default_quit() -> String {
    "Ctrl+Alt+Q".to_string()
}
fn default_hard_shutdown() -> String {
    "Ctrl+Alt+X".to_string()
}

/// Validates and canonicalizes a hotkey string (e.g. `"ctrl + alt + t"` -> `"Ctrl+Alt+T"`).
/// Requires at least one modifier (`Ctrl`, `Alt`, `Shift`, or `Win`) so normal typing is never hijacked.
pub fn normalize_hotkey_string(input: &str) -> Result<String, AppError> {
    let (mods, code, key_label) = parse_parts(input)?;
    let mut parts: Vec<&str> = Vec::with_capacity(4);
    if mods.contains(Modifiers::CONTROL) {
        parts.push("Ctrl");
    }
    if mods.contains(Modifiers::ALT) {
        parts.push("Alt");
    }
    if mods.contains(Modifiers::SHIFT) {
        parts.push("Shift");
    }
    if mods.contains(Modifiers::META) {
        parts.push("Win");
    }
    let _ = code;
    parts.push(key_label);
    Ok(parts.join("+"))
}

/// Parses a validated shortcut string into a `global_hotkey::hotkey::HotKey`.
pub fn parse_hotkey_string(input: &str) -> Result<HotKey, AppError> {
    let (mods, code, _) = parse_parts(input)?;
    Ok(HotKey::new(Some(mods), code))
}

fn parse_parts(input: &str) -> Result<(Modifiers, Code, &'static str), AppError> {
    let mut mods = Modifiers::empty();
    let mut key_code: Option<(Code, &'static str)> = None;

    for raw in input.split('+') {
        let token = raw.trim();
        if token.is_empty() {
            continue;
        }
        match token.to_ascii_lowercase().as_str() {
            "ctrl" | "control" => mods |= Modifiers::CONTROL,
            "alt" => mods |= Modifiers::ALT,
            "shift" => mods |= Modifiers::SHIFT,
            "win" | "super" | "meta" => mods |= Modifiers::META,
            other => {
                if key_code.is_some() {
                    return Err(AppError::Config(format!(
                        "hotkey '{input}' specifies multiple primary keys"
                    )));
                }
                key_code = Some(parse_key_code(other).ok_or_else(|| {
                    AppError::Config(format!("unsupported hotkey key '{token}' in '{input}'"))
                })?);
            }
        }
    }

    if mods.is_empty() {
        return Err(AppError::Config(format!(
            "hotkey '{input}' must include at least one modifier (Ctrl, Alt, Shift, or Win)"
        )));
    }
    let (code, label) = key_code
        .ok_or_else(|| AppError::Config(format!("hotkey '{input}' is missing a primary key")))?;
    Ok((mods, code, label))
}

fn parse_key_code(lower: &str) -> Option<(Code, &'static str)> {
    match lower {
        "a" | "keya" => Some((Code::KeyA, "A")),
        "b" | "keyb" => Some((Code::KeyB, "B")),
        "c" | "keyc" => Some((Code::KeyC, "C")),
        "d" | "keyd" => Some((Code::KeyD, "D")),
        "e" | "keye" => Some((Code::KeyE, "E")),
        "f" | "keyf" => Some((Code::KeyF, "F")),
        "g" | "keyg" => Some((Code::KeyG, "G")),
        "h" | "keyh" => Some((Code::KeyH, "H")),
        "i" | "keyi" => Some((Code::KeyI, "I")),
        "j" | "keyj" => Some((Code::KeyJ, "J")),
        "k" | "keyk" => Some((Code::KeyK, "K")),
        "l" | "keyl" => Some((Code::KeyL, "L")),
        "m" | "keym" => Some((Code::KeyM, "M")),
        "n" | "keyn" => Some((Code::KeyN, "N")),
        "o" | "keyo" => Some((Code::KeyO, "O")),
        "p" | "keyp" => Some((Code::KeyP, "P")),
        "q" | "keyq" => Some((Code::KeyQ, "Q")),
        "r" | "keyr" => Some((Code::KeyR, "R")),
        "s" | "keys" => Some((Code::KeyS, "S")),
        "t" | "keyt" => Some((Code::KeyT, "T")),
        "u" | "keyu" => Some((Code::KeyU, "U")),
        "v" | "keyv" => Some((Code::KeyV, "V")),
        "w" | "keyw" => Some((Code::KeyW, "W")),
        "x" | "keyx" => Some((Code::KeyX, "X")),
        "y" | "keyy" => Some((Code::KeyY, "Y")),
        "z" | "keyz" => Some((Code::KeyZ, "Z")),
        "0" | "digit0" => Some((Code::Digit0, "0")),
        "1" | "digit1" => Some((Code::Digit1, "1")),
        "2" | "digit2" => Some((Code::Digit2, "2")),
        "3" | "digit3" => Some((Code::Digit3, "3")),
        "4" | "digit4" => Some((Code::Digit4, "4")),
        "5" | "digit5" => Some((Code::Digit5, "5")),
        "6" | "digit6" => Some((Code::Digit6, "6")),
        "7" | "digit7" => Some((Code::Digit7, "7")),
        "8" | "digit8" => Some((Code::Digit8, "8")),
        "9" | "digit9" => Some((Code::Digit9, "9")),
        "f1" => Some((Code::F1, "F1")),
        "f2" => Some((Code::F2, "F2")),
        "f3" => Some((Code::F3, "F3")),
        "f4" => Some((Code::F4, "F4")),
        "f5" => Some((Code::F5, "F5")),
        "f6" => Some((Code::F6, "F6")),
        "f7" => Some((Code::F7, "F7")),
        "f8" => Some((Code::F8, "F8")),
        "f9" => Some((Code::F9, "F9")),
        "f10" => Some((Code::F10, "F10")),
        "f11" => Some((Code::F11, "F11")),
        "f12" => Some((Code::F12, "F12")),
        "end" => Some((Code::End, "End")),
        "delete" | "del" => Some((Code::Delete, "Delete")),
        "backspace" => Some((Code::Backspace, "Backspace")),
        "pause" => Some((Code::Pause, "Pause")),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_and_normalizes_custom_hotkeys_and_rejects_bare_keys() {
        assert_eq!(
            normalize_hotkey_string("ctrl + shift + f9").unwrap(),
            "Ctrl+Shift+F9"
        );
        assert_eq!(normalize_hotkey_string("alt+ctrl+a").unwrap(), "Ctrl+Alt+A");
        assert_eq!(
            normalize_hotkey_string("ctrl+alt+end").unwrap(),
            "Ctrl+Alt+End"
        );
        assert!(parse_hotkey_string("Ctrl+Alt+G").is_ok());
        assert!(parse_hotkey_string("Ctrl+Alt+X").is_ok());
        assert_eq!(HotkeyConfig::default().hard_shutdown, "Ctrl+Alt+X");
        // Bare keys without modifiers must be rejected so typing is never hijacked.
        assert!(parse_hotkey_string("T").is_err());
        assert!(parse_hotkey_string("Ctrl+").is_err());
        assert!(parse_hotkey_string("Ctrl+UnknownKey").is_err());
    }
}
