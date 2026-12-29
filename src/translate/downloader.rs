use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

use serde::Serialize;
use sha2::{Digest, Sha256};
use ureq::ResponseExt;

use crate::error::TranslateError;

const FIREFOX_HF_REPO_BASE: &str =
    "https://huggingface.co/marcosremar2/firefox-translations-ucast-onnx/resolve/main";
const XENOVA_HF_BASE: &str = "https://huggingface.co/Xenova";
const LEGACY_HF_REPO_BASE: &str =
    "https://huggingface.co/onnx-community/opus-mt-tc-big-en-tr/resolve/main";
const CHROME_USER_AGENT: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelFormat {
    /// Mozilla Firefox Translations / Bergamot Student INT8 (~34-56 MB total, 2-4 layer SSRU
    /// decoder, ~25-40 MB active RAM, ~120-250 ms per 12-block screen on CPU).
    FirefoxBergamotInt8,
    /// Compact Xenova/Helsinki-NLP Opus-MT INT8 (`encoder_model_int8.onnx` +
    /// `decoder_model_merged_int8.onnx` + `source.spm`, ~101-110 MB, 6-layer `d_model=512`
    /// batched KV-cache) covering `tr-en`, `ja-en`, `ko-en`, `zh-en`, `ar-en`, `hi-en`, `sv-en`,
    /// and `en-sv`.
    OpusMtInt8,
    /// Legacy `opus-mt-tc-big-en-tr` INT8 encoder + merged Q4 decoder (~459 MB).
    LegacyOpusMtQ4,
}

impl ModelFormat {
    /// Returns the short UI/IPC identifier for this ONNX engine (`"firefox_int8"`, `"opus_int8"`, or `"opus_q4"`).
    pub fn engine_tag(self) -> &'static str {
        match self {
            Self::FirefoxBergamotInt8 => "firefox_int8",
            Self::OpusMtInt8 => "opus_int8",
            Self::LegacyOpusMtQ4 => "opus_q4",
        }
    }
}

pub struct ModelAssetSpec {
    pub remote_rel_path: &'static str,
    pub local_filename: &'static str,
    pub min_bytes: u64,
    pub pinned_sha256: Option<&'static str>,
}

/// Static specification of a verified offline INT8 ONNX language pack with pinned SHA-256 digests:
/// - **24 Firefox Translations / Bergamot Student INT8** packs (`marcosremar2/firefox-translations-ucast-onnx`, MPL-2.0)
/// - **8 Opus-MT INT8** packs (`Xenova/opus-mt-*`, CC-BY-4.0 / Apache-2.0) completing bidirectional
///   coverage for `tr`, `ja`, `ko`, `zh`, `ar`, `hi`, and `sv`.
#[derive(Debug, Clone, Copy)]
pub struct FirefoxPairSpec {
    pub pair_id: &'static str,
    pub src: &'static str,
    pub dst: &'static str,
    pub format: ModelFormat,
    pub approx_mb: f32,
    pub encoder_sha256: &'static str,
    pub decoder_sha256: &'static str,
    pub spm_sha256: Option<&'static str>,
}

/// Complete verified registry of all 32 ready offline INT8 ONNX packs:
/// - **16 English -> target packs:** 15 Firefox INT8 (`en-tr`, `en-de`, `en-fr`, `en-es`, `en-it`,
///   `en-pt`, `en-ru`, `en-uk`, `en-ar`, `en-zh`, `en-ja`, `en-ko`, `en-hi`, `en-nl`, `en-pl`) +
///   1 Opus-MT INT8 (`en-sv`)
/// - **16 source -> English packs:** 9 Firefox INT8 (`de-en`, `fr-en`, `es-en`, `it-en`, `pt-en`,
///   `ru-en`, `uk-en`, `nl-en`, `pl-en`) + 7 Opus-MT INT8 (`tr-en`, `ja-en`, `ko-en`, `zh-en`,
///   `ar-en`, `hi-en`, `sv-en`)
///
/// Plus **240 automatic 2-hop English pivot combinations** (`src -> en -> dst`), covering 17
/// languages (18 codes including `zh-CN`/`zh-TW`) bidirectionally 100% offline.
pub const FIREFOX_PAIR_REGISTRY: &[FirefoxPairSpec] = &[
    // --- English -> 15 Firefox INT8 targets ---
    FirefoxPairSpec {
        pair_id: "en-tr",
        src: "en",
        dst: "tr",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 34.0,
        encoder_sha256: "df29982f3b3a994e7c0c70e326532a0a3b4605076794076d318066d7d4f2ec9d",
        decoder_sha256: "1132b8f7c06b937cb0cfcac933a43888e831f2dae4021c33215de49931f0bc44",
        spm_sha256: Some("a220363d60391f7ce3df8ec9785424dbc00c24d5786d1a4308cf8ca3ed3385c2"),
    },
    FirefoxPairSpec {
        pair_id: "en-es",
        src: "en",
        dst: "es",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.7,
        encoder_sha256: "57a76352f7d9d476f32937c212c0fd9b0f0376ec4329f1941a67a7e91de22918",
        decoder_sha256: "9738584566d768d37d843712e1a221fa7aea6875fba47f74f6a8026839cfd668",
        spm_sha256: Some("5ae254fa9b15aa182e70fd2a6186b1333c63a29a48043a9224c6aa4fcac058ad"),
    },
    FirefoxPairSpec {
        pair_id: "en-de",
        src: "en",
        dst: "de",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.6,
        encoder_sha256: "84dcfc47d34b9649d1a6fd294576e978bb9ba4f2b12780deb36b60bd689f803d",
        decoder_sha256: "14e5d2b597593bb9a264a43ee75cf731a074eb96441e7c89bfe68f49a5eec3dc",
        spm_sha256: Some("69f730becafa48e3bb2c244eab66456877c08959a02f2bd5519b5a3088b62f9c"),
    },
    FirefoxPairSpec {
        pair_id: "en-fr",
        src: "en",
        dst: "fr",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.7,
        encoder_sha256: "fef7c752aa30848036af36e47c05f1cecc9e7baba484a48a8f90b04c7c4f7cc5",
        decoder_sha256: "e790b008c0be64300404fe1306aca3b5be357a0bf7494a16e5f65ef6eaaac593",
        spm_sha256: Some("783abf3abe075afdf8d85d233994bef2c3a064e935ab1bed946820aff6ac002a"),
    },
    FirefoxPairSpec {
        pair_id: "en-it",
        src: "en",
        dst: "it",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.6,
        encoder_sha256: "b67e7083c71210408fcec73d14f13725009c6ec707482287b4509170b9b92020",
        decoder_sha256: "1a3c56785fa82ac50aa6f368aef1f38f8cd234e61b83c4a99e903e2a2cc7efbb",
        spm_sha256: Some("3ef0211d4ae6db21440892f180f2019fe2bfc110a330ffa9d2eca9665e4f2bc5"),
    },
    FirefoxPairSpec {
        pair_id: "en-pt",
        src: "en",
        dst: "pt",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.7,
        encoder_sha256: "bc8ab6cad900efbd271a8fde8d4c28cd6e9982a22a9a95abde69ca7deb932e4d",
        decoder_sha256: "0f8713d9d3a9bb8188cc50d59ce349f4d946ef8c64bad1fc02cf195d5d5eecc7",
        spm_sha256: Some("d9f46182823d5bbc84201252b2dfcac28f63e561f0ec827ed858f241864c9def"),
    },
    FirefoxPairSpec {
        pair_id: "en-ru",
        src: "en",
        dst: "ru",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.9,
        encoder_sha256: "5104a6ea6f20d86491476bde59f618611fb5fb47043abbb4a403e1aaa92c259b",
        decoder_sha256: "a5b96393413c210e039644473ae35182e450039cdd06ca4861542f32ae056be6",
        spm_sha256: Some("56ee63e14e8cb926c394242adc3ed7cc602644c3d33058cff2ce2959d52a6258"),
    },
    FirefoxPairSpec {
        pair_id: "en-uk",
        src: "en",
        dst: "uk",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 56.0,
        encoder_sha256: "b90344e0d3a8af81796448462a35b04c3679ceaa73c42b8d07c0ec9472b5ebd8",
        decoder_sha256: "eaa9e4f69ca444ade525a04db3e9ed93a9d922e770413a8fbf65dab705a5f135",
        spm_sha256: Some("4dd6a91feff71e745395dcc0d52f885848ca0d843d5f70628ca51b3be1b70b45"),
    },
    FirefoxPairSpec {
        pair_id: "en-ar",
        src: "en",
        dst: "ar",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.8,
        encoder_sha256: "14f1f633a98e6f9c05076ba1a2a6c7465174c6b8cd52d41c91976c530ee4d7a3",
        decoder_sha256: "df5e10f6cdeb2f868a99679bef4f07d0bb1361e3380d0fba71cbfb585943f2f5",
        spm_sha256: Some("8d93c54aa5e2044c416ec680b5ff9af0227bd698521666e8b1a1ea1b041fbae8"),
    },
    FirefoxPairSpec {
        pair_id: "en-zh",
        src: "en",
        dst: "zh",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.6,
        encoder_sha256: "c17126cff9aef1d316b780f0beb5f8d45ac79aced0e4ce99e112e286619b2a0d",
        decoder_sha256: "2ef23c23e52739d009334af2678225b0908332619345f2ceeed75728e86abbf8",
        spm_sha256: Some("bd9b65504acc6d9726dd281f7defc2adb7c2c22d0688fe2f84697de25197c8c5"),
    },
    FirefoxPairSpec {
        pair_id: "en-ja",
        src: "en",
        dst: "ja",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.6,
        encoder_sha256: "ddfe32d79e2ef6dda76801299393ad64705cf161523716c10235fff207ec5973",
        decoder_sha256: "71c2e2cf5290382c5ed4b013cae20bc4c00d4105d1cc7c400f80063da3e3aa73",
        spm_sha256: Some("970c98d174fc01e0339fbabbf45af36a4be3f26f819ec1a5ea1189f71e091889"),
    },
    FirefoxPairSpec {
        pair_id: "en-ko",
        src: "en",
        dst: "ko",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.6,
        encoder_sha256: "2fafd012fdff22f0f07819a5c239331163fe21c8a03f16d4a91eeeb216a75e22",
        decoder_sha256: "4bb731df158b4488c01418460d70621bfafdce7f92994e5346b2ce763ed11ec3",
        spm_sha256: Some("8d4e3141868efd410eb86c2b60d41aa6bc6b46e4c4b2c0b85e3792493c69d802"),
    },
    FirefoxPairSpec {
        pair_id: "en-hi",
        src: "en",
        dst: "hi",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 34.4,
        encoder_sha256: "2e9c6376771a61872342baa022f3f8733db369a96cb174c188a4381add7776cf",
        decoder_sha256: "2d6a462a14346f1c5847876cb3cbf3691e3fe1a1eb8727092b8446332a41fcde",
        spm_sha256: Some("8017cbf812bae400794c424699b89de90db06ac7a4ca67a420013a9f68b270c1"),
    },
    FirefoxPairSpec {
        pair_id: "en-nl",
        src: "en",
        dst: "nl",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.6,
        encoder_sha256: "06d4e3cb7b8c93b93e2216362645a31e5bf7ea705ac06d49b678583f0ed3f5de",
        decoder_sha256: "745716cf2bcff89b1900456fd074f9859232e8ce2678e3bd58de1c6b3ec272b4",
        spm_sha256: Some("c09588ca5662b230ed65bd39a07f58d9f7dd21c3a19e4aeb1bff39bf3b297c56"),
    },
    FirefoxPairSpec {
        pair_id: "en-pl",
        src: "en",
        dst: "pl",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.7,
        encoder_sha256: "b69f0883be644ca57a912442e03dda6017779c7b294e171650454fe5915a79c2",
        decoder_sha256: "7bac8b0d1edfd7e9b350f61392739e35c775893bb032c1dbb806e8fd9eca8493",
        spm_sha256: Some("2000f182efa8ce5f69bc3f9e574666b5bc2c0af684eedd32f69d15aa9021ea85"),
    },
    FirefoxPairSpec {
        pair_id: "en-sv",
        src: "en",
        dst: "sv",
        format: ModelFormat::OpusMtInt8,
        approx_mb: 101.2,
        encoder_sha256: "9cb3ab1d4cc47259e7950c1478b36edd17ffe869202fded42d284cadebe191a3",
        decoder_sha256: "4c7a2d6d78ede57d86040898e41d00ae3b163cd3e18ceaa680f47a847c4c1084",
        spm_sha256: None,
    },
    // --- 9 Firefox INT8 sources -> English ---
    FirefoxPairSpec {
        pair_id: "de-en",
        src: "de",
        dst: "en",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.6,
        encoder_sha256: "542767922c0a718c6cc2cf78716f8075bcc0c1d3e97722a29c49d546eb5e1c76",
        decoder_sha256: "c247e3b4348f110290bf8fff8fbf1dde105caa488ee9ca0d2f989a8b4f97ae70",
        spm_sha256: Some("69f730becafa48e3bb2c244eab66456877c08959a02f2bd5519b5a3088b62f9c"),
    },
    FirefoxPairSpec {
        pair_id: "fr-en",
        src: "fr",
        dst: "en",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.7,
        encoder_sha256: "e9a23eff9791d78be894440e7fd6ecf2c2b413a883e0c2c2a3efc9591241de93",
        decoder_sha256: "96739a099351e9cf36cf14f3a31dfce578e1952e52df4a75c102bcbe174c4383",
        spm_sha256: Some("783abf3abe075afdf8d85d233994bef2c3a064e935ab1bed946820aff6ac002a"),
    },
    FirefoxPairSpec {
        pair_id: "es-en",
        src: "es",
        dst: "en",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.7,
        encoder_sha256: "23823ab989573a3310c39089693db154cc04423d89834b46d9d0f6ee0c32198f",
        decoder_sha256: "cbe5b769469512b88ce66509eca40f5362c39cf2cb27bcd247cf88a0b2af82a1",
        spm_sha256: Some("5ae254fa9b15aa182e70fd2a6186b1333c63a29a48043a9224c6aa4fcac058ad"),
    },
    FirefoxPairSpec {
        pair_id: "it-en",
        src: "it",
        dst: "en",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.6,
        encoder_sha256: "21ce7a3e1c983ad4a80c1bca49411866909e445acddaf9f9820cb98910030046",
        decoder_sha256: "4249f75ec859c564144c99bc9827edb2828d85cc8738a407a8e22b827537f6a8",
        spm_sha256: Some("3ef0211d4ae6db21440892f180f2019fe2bfc110a330ffa9d2eca9665e4f2bc5"),
    },
    FirefoxPairSpec {
        pair_id: "pt-en",
        src: "pt",
        dst: "en",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.7,
        encoder_sha256: "61158bb26c90e261217e7ef42fef9366c5a83691633e7618b266678ee7d2032a",
        decoder_sha256: "d573f909acab7624655da02acfab5c01f66e663b3bcb75d4e2f634996440ff58",
        spm_sha256: Some("d9f46182823d5bbc84201252b2dfcac28f63e561f0ec827ed858f241864c9def"),
    },
    FirefoxPairSpec {
        pair_id: "ru-en",
        src: "ru",
        dst: "en",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 56.0,
        encoder_sha256: "a41f5a44e8d4149dc807d42c05de545f64ce0da1d5cef6159953522bf68284f7",
        decoder_sha256: "f74e8bac7c25b54a48575d675a36a097ac97ef07b141030cdf689a9055c16f9a",
        spm_sha256: Some("de8af5f87e231ee4016cec4bb482e6b584cb1ca34dcb624fc7b8398f25bb35df"),
    },
    FirefoxPairSpec {
        pair_id: "uk-en",
        src: "uk",
        dst: "en",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 34.3,
        encoder_sha256: "fbe60a4f3c10bd4ed56e626b118b3b15291c7b0e6bd484160f6450440c6d750c",
        decoder_sha256: "b853a09cbfc569c0a9358fd2233b2cb3813fb20f9a66345abc7a1f700591a653",
        spm_sha256: Some("8b51480dfc4ca2d7a08d2bfdaa9e57353ca97e6cf3d5f9aba4c0179d3665bfc0"),
    },
    FirefoxPairSpec {
        pair_id: "nl-en",
        src: "nl",
        dst: "en",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.6,
        encoder_sha256: "3ef16327ebe25e7fe5c3daa14d10c24ff024ef7dc458bf97c615d4b64ccf9255",
        decoder_sha256: "c81ae29957ac5b79641f6b7fe4254452f22c53806ec716489dad205e26b3c0a5",
        spm_sha256: Some("c09588ca5662b230ed65bd39a07f58d9f7dd21c3a19e4aeb1bff39bf3b297c56"),
    },
    FirefoxPairSpec {
        pair_id: "pl-en",
        src: "pl",
        dst: "en",
        format: ModelFormat::FirefoxBergamotInt8,
        approx_mb: 55.7,
        encoder_sha256: "7b14e850b2842559882b98a5f8cead02eddc682e1bd23ea0a0331ddbb7752ece",
        decoder_sha256: "3456851760ecfb8aee5175e9b1e354972a5163ee665b7897f17b56f1cbdb76a3",
        spm_sha256: Some("2000f182efa8ce5f69bc3f9e574666b5bc2c0af684eedd32f69d15aa9021ea85"),
    },
    // --- 7 Opus-MT INT8 sources -> English (completing tr, ja, ko, zh, ar, hi, sv) ---
    FirefoxPairSpec {
        pair_id: "tr-en",
        src: "tr",
        dst: "en",
        format: ModelFormat::OpusMtInt8,
        approx_mb: 107.4,
        encoder_sha256: "27b0d9ba97dbf3db578c15a526f2b2ba39cf3f7740839f0debefd4dbfe9f8a19",
        decoder_sha256: "607ad309a59a52182676e0c9aa50ba823203bf20e555c73d5bb909c734522a18",
        spm_sha256: None,
    },
    FirefoxPairSpec {
        pair_id: "ja-en",
        src: "ja",
        dst: "en",
        format: ModelFormat::OpusMtInt8,
        approx_mb: 105.6,
        encoder_sha256: "3cec5701088cb075978e396dd7fb6b9f9408cf139d02f4820ec37d3849a76dae",
        decoder_sha256: "ae2a66164cb6480f5e716be510656edc26605320c7f76d9ee7a7b06471e5069c",
        spm_sha256: None,
    },
    FirefoxPairSpec {
        pair_id: "ko-en",
        src: "ko",
        dst: "en",
        format: ModelFormat::OpusMtInt8,
        approx_mb: 110.1,
        encoder_sha256: "9895664de2c4dc9595a6c864d28d1e5383e328ebee652330876dacf04b4425f5",
        decoder_sha256: "14b16a02310199746c3640c776613ff1e27669b432e57fce1f30f70e497720ed",
        spm_sha256: None,
    },
    FirefoxPairSpec {
        pair_id: "zh-en",
        src: "zh",
        dst: "en",
        format: ModelFormat::OpusMtInt8,
        approx_mb: 110.0,
        encoder_sha256: "c285f52c59ae2dee7778050a805ce6af9d6e1579edd9d36e92cd68b58f61ca70",
        decoder_sha256: "cc632b896b0248fdf15a2cac2daa4c57cc99447810b58f781196dc962e21592f",
        spm_sha256: None,
    },
    FirefoxPairSpec {
        pair_id: "ar-en",
        src: "ar",
        dst: "en",
        format: ModelFormat::OpusMtInt8,
        approx_mb: 108.4,
        encoder_sha256: "c95b80aad377b35481f5c828b984c5a05a08c5dc97767bea6d219eb80f982e3c",
        decoder_sha256: "e782fb4f915303df4bcbded070eb4fb7cbd2b58103c6d04654e265f6334d4f0e",
        spm_sha256: None,
    },
    FirefoxPairSpec {
        pair_id: "hi-en",
        src: "hi",
        dst: "en",
        format: ModelFormat::OpusMtInt8,
        approx_mb: 106.8,
        encoder_sha256: "f68f37830f7dc0877c34ca3c4f3dfc85e1c6681997f50ca61f87e5ab61f9f0bc",
        decoder_sha256: "9ea11042f365661df0eb7a5e81a327f32ed1fd4e3ab57c6aa400a5cecee95679",
        spm_sha256: Some("dd20c408ec4568361d32b41080e3f6fa5b82895135bd25c2747b2c145e42d07b"),
    },
    FirefoxPairSpec {
        pair_id: "sv-en",
        src: "sv",
        dst: "en",
        format: ModelFormat::OpusMtInt8,
        approx_mb: 101.2,
        encoder_sha256: "0f4c7e37461d5caa2bb5f1c0e48949663dcedf25c829d0141d1a0f3d004a0610",
        decoder_sha256: "bbacb1a63e687a862925aaee45d80fda32f3a8672523e0ddd39d263192132826",
        spm_sha256: None,
    },
];

/// Route plan for translating `(source_lang -> target_lang)` via local Firefox INT8 SSRU packs.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum OfflineRoute {
    /// Direct 1-hop model (e.g. `en-tr`, `de-en`, `en-ja`).
    Direct { pair: String },
    /// Automatic 2-hop English pivot (`hop1: src-en`, `hop2: en-dst`).
    Pivot { hop1: String, hop2: String },
    /// Pair is not covered by the local INT8 registry (falls back to Ultra-Lite / BYOK).
    Unsupported,
}

impl OfflineRoute {
    /// Returns `true` when this route is served by either a 1-hop direct pack or a 2-hop English pivot.
    pub fn is_supported(&self) -> bool {
        !matches!(self, Self::Unsupported)
    }

    /// Returns the ordered pair IDs required on disk (1 pair for `Direct`, 2 for `Pivot`, empty for `Unsupported`).
    pub fn required_pairs(&self) -> Vec<&str> {
        match self {
            Self::Direct { pair } => vec![pair.as_str()],
            Self::Pivot { hop1, hop2 } => vec![hop1.as_str(), hop2.as_str()],
            Self::Unsupported => Vec::new(),
        }
    }
}

/// UI/IPC summary of one downloadable offline INT8 language pack.
#[derive(Debug, Clone, Serialize)]
pub struct OfflinePairInfo {
    pub pair_id: String,
    pub src: String,
    pub dst: String,
    pub engine: String,
    pub approx_mb: f32,
    pub installed: bool,
    pub disk_bytes: u64,
}

/// Live progress payload emitted while downloading an offline Firefox INT8 pack.
#[derive(Debug, Clone, Serialize)]
pub struct DownloadProgressEvent {
    pub pair_id: String,
    pub file_name: String,
    pub file_index: usize,
    pub total_files: usize,
    pub bytes_downloaded: u64,
    pub total_bytes: u64,
    pub percent: f32,
}

/// Normalizes Velox language codes (`zh-CN`, `zh-TW`, `en-US`, etc.) to Firefox registry codes.
pub fn normalize_firefox_lang(code: &str) -> String {
    let low = code.trim().to_ascii_lowercase();
    match low.as_str() {
        "zh-cn" | "zh-tw" | "zh-hans" | "zh-hant" | "zh" => "zh".to_string(),
        "en-us" | "en-gb" | "en" => "en".to_string(),
        "pt-br" | "pt-pt" | "pt" => "pt".to_string(),
        other => other.to_string(),
    }
}

/// Looks up a verified pair in `FIREFOX_PAIR_REGISTRY` (strict allowlist).
pub fn find_firefox_pair(pair_id: &str) -> Option<&'static FirefoxPairSpec> {
    FIREFOX_PAIR_REGISTRY
        .iter()
        .find(|p| p.pair_id.eq_ignore_ascii_case(pair_id))
}

/// Resolves whether `(source_lang -> target_lang)` runs as 1-hop Direct, 2-hop English Pivot,
/// or Unsupported offline.
pub fn resolve_offline_route(source_lang: &str, target_lang: &str) -> OfflineRoute {
    let raw_src = normalize_firefox_lang(source_lang);
    let dst = normalize_firefox_lang(target_lang);
    // `auto -> X` (for non-English targets) defaults to `en -> X` direct local model, matching
    // existing `auto -> tr` ergonomics across all 15 `en -> *` targets.
    let src = if raw_src == "auto" {
        if dst == "en" {
            return OfflineRoute::Unsupported;
        }
        "en".to_string()
    } else {
        raw_src
    };

    if src == dst {
        return OfflineRoute::Unsupported;
    }

    let direct_id = format!("{src}-{dst}");
    if let Some(spec) = find_firefox_pair(&direct_id) {
        return OfflineRoute::Direct {
            pair: spec.pair_id.to_string(),
        };
    }

    if src != "en" && dst != "en" {
        let hop1_id = format!("{src}-en");
        let hop2_id = format!("en-{dst}");
        if let (Some(s1), Some(s2)) = (find_firefox_pair(&hop1_id), find_firefox_pair(&hop2_id)) {
            return OfflineRoute::Pivot {
                hop1: s1.pair_id.to_string(),
                hop2: s2.pair_id.to_string(),
            };
        }
    }

    OfflineRoute::Unsupported
}

/// Resolves the shared models root directory (`%LOCALAPPDATA%\velox-overlay\models`) from either
/// a pair directory (`.../models/firefox-en-tr-int8` or `.../models/opus-mt-tc-big-en-tr`) or
/// an already-root directory.
pub fn models_root_dir(model_dir: &Path) -> PathBuf {
    let is_pair_leaf = model_dir
        .file_name()
        .and_then(|n| n.to_str())
        .is_some_and(|name| {
            let low = name.to_ascii_lowercase();
            (low.starts_with("firefox-") && low.ends_with("-int8"))
                || (low.starts_with("opus-") && low.ends_with("-int8"))
                || low.starts_with("opus-mt-")
        });
    if is_pair_leaf
        && let Some(parent) = model_dir.parent()
        && !parent.as_os_str().is_empty()
    {
        return parent.to_path_buf();
    }
    model_dir.to_path_buf()
}

/// Returns the canonical on-disk directory for a registered pair
/// (`firefox-<src>-<dst>-int8` or `opus-<src>-<dst>-int8`).
/// Rejects any pair ID outside `FIREFOX_PAIR_REGISTRY` to prevent path traversal.
pub fn firefox_pair_dir(models_root: &Path, pair_id: &str) -> Option<PathBuf> {
    let spec = find_firefox_pair(pair_id)?;
    let prefix = match spec.format {
        ModelFormat::FirefoxBergamotInt8 => "firefox",
        ModelFormat::OpusMtInt8 | ModelFormat::LegacyOpusMtQ4 => "opus",
    };
    Some(models_root.join(format!("{prefix}-{}-int8", spec.pair_id)))
}

/// Ultra-lightweight Firefox Translations / Bergamot Student INT8 EN->TR model (~34.0 MB total,
/// MPL-2.0, FLEURS chrF 61.3 / COMET 0.873) with 100% pinned SHA-256 supply-chain verification.
pub const FIREFOX_EN_TR_ASSETS: &[ModelAssetSpec] = &[
    ModelAssetSpec {
        remote_rel_path: "en-tr/encoder_model.int8.onnx",
        local_filename: "encoder_model.int8.onnx",
        min_bytes: 1_000_000,
        pinned_sha256: Some("df29982f3b3a994e7c0c70e326532a0a3b4605076794076d318066d7d4f2ec9d"),
    },
    ModelAssetSpec {
        remote_rel_path: "en-tr/decoder_model_merged.int8.onnx",
        local_filename: "decoder_model_merged.int8.onnx",
        min_bytes: 1_000_000,
        pinned_sha256: Some("1132b8f7c06b937cb0cfcac933a43888e831f2dae4021c33215de49931f0bc44"),
    },
    ModelAssetSpec {
        remote_rel_path: "en-tr/source.spm",
        local_filename: "source.spm",
        min_bytes: 100_000,
        pinned_sha256: Some("a220363d60391f7ce3df8ec9785424dbc00c24d5786d1a4308cf8ca3ed3385c2"),
    },
    ModelAssetSpec {
        remote_rel_path: "en-tr/vocab.json",
        local_filename: "vocab.json",
        min_bytes: 100_000,
        pinned_sha256: Some("7bdc8cee606b4fae9dee8e540838eacd7bfd7fa2e811338cf549b2f575866d1a"),
    },
    ModelAssetSpec {
        remote_rel_path: "en-tr/target_vocab.json",
        local_filename: "target_vocab.json",
        min_bytes: 100_000,
        pinned_sha256: Some("04478784dbb623cd0b25e4b582ced63c35e280699051f46cd843e52a2e11e527"),
    },
    ModelAssetSpec {
        remote_rel_path: "en-tr/model.yml",
        local_filename: "model.yml",
        min_bytes: 200,
        pinned_sha256: Some("9f2f4789e7b3f4d16260f7109877a513cab04dac6c58fa7f7712bf38c68e90f0"),
    },
];

/// Legacy compact 2-file ONNX layout (`encoder_model_int8.onnx` 129 MB + single merged
/// `decoder_model_merged_q4.onnx` 288 MB) kept for backwards compatibility & side-by-side benchmarks.
pub const EN_TR_ASSETS: &[ModelAssetSpec] = &[
    ModelAssetSpec {
        remote_rel_path: "onnx/encoder_model_int8.onnx",
        local_filename: "encoder_model_int8.onnx",
        min_bytes: 1_000_000,
        pinned_sha256: Some("58bfc076347346049a52a8d53b1f6e4664af74e9737aded374d7d1f78805f46e"),
    },
    ModelAssetSpec {
        remote_rel_path: "onnx/decoder_model_merged_q4.onnx",
        local_filename: "decoder_model_merged_q4.onnx",
        min_bytes: 1_000_000,
        pinned_sha256: Some("67792a71f8c5ed028b24d5122901eb8bfb194922ebf62f9beca405dbe24681c3"),
    },
    ModelAssetSpec {
        remote_rel_path: "tokenizer.json",
        local_filename: "tokenizer.json",
        min_bytes: 100_000,
        pinned_sha256: None,
    },
    ModelAssetSpec {
        remote_rel_path: "vocab.json",
        local_filename: "vocab.json",
        min_bytes: 100_000,
        pinned_sha256: None,
    },
    ModelAssetSpec {
        remote_rel_path: "config.json",
        local_filename: "config.json",
        min_bytes: 200,
        pinned_sha256: None,
    },
    ModelAssetSpec {
        remote_rel_path: "generation_config.json",
        local_filename: "generation_config.json",
        min_bytes: 50,
        pinned_sha256: None,
    },
];

/// Legacy duplicate decoder files cleaned up automatically after migrating to merged Q4.
const LEGACY_CLEANUP_FILES: &[&str] = &[
    "decoder_model_int8.onnx",
    "decoder_with_past_model_int8.onnx",
];

#[derive(Debug, Clone)]
pub struct ModelPaths {
    pub format: ModelFormat,
    pub encoder: PathBuf,
    pub decoder_merged: PathBuf,
    pub tokenizer: PathBuf,
    pub vocab: PathBuf,
    pub target_vocab: PathBuf,
    pub config: PathBuf,
    pub generation_config: PathBuf,
}

fn assets_present(dir: &Path, specs: &[ModelAssetSpec]) -> bool {
    specs.iter().all(|spec| {
        let p = dir.join(spec.local_filename);
        fs::metadata(&p)
            .map(|m| m.is_file() && m.len() >= spec.min_bytes)
            .unwrap_or(false)
    })
}

/// Compact Xenova/Helsinki-NLP Opus-MT INT8 5-file layout (`encoder_model_int8.onnx` +
/// `decoder_model_merged_int8.onnx` + `source.spm` + `vocab.json` + `config.json`, ~101-110 MB).
pub const OPUS_INT8_REQUIRED_FILES: &[ModelAssetSpec] = &[
    ModelAssetSpec {
        remote_rel_path: "onnx/encoder_model_int8.onnx",
        local_filename: "encoder_model_int8.onnx",
        min_bytes: 1_000_000,
        pinned_sha256: None,
    },
    ModelAssetSpec {
        remote_rel_path: "onnx/decoder_model_merged_int8.onnx",
        local_filename: "decoder_model_merged_int8.onnx",
        min_bytes: 1_000_000,
        pinned_sha256: None,
    },
    ModelAssetSpec {
        remote_rel_path: "source.spm",
        local_filename: "source.spm",
        min_bytes: 100_000,
        pinned_sha256: None,
    },
    ModelAssetSpec {
        remote_rel_path: "vocab.json",
        local_filename: "vocab.json",
        min_bytes: 100_000,
        pinned_sha256: None,
    },
    ModelAssetSpec {
        remote_rel_path: "config.json",
        local_filename: "config.json",
        min_bytes: 200,
        pinned_sha256: None,
    },
];

fn pair_files_present(dir: &Path, format: ModelFormat) -> bool {
    match format {
        ModelFormat::FirefoxBergamotInt8 => assets_present(dir, FIREFOX_EN_TR_ASSETS),
        ModelFormat::OpusMtInt8 => assets_present(dir, OPUS_INT8_REQUIRED_FILES),
        ModelFormat::LegacyOpusMtQ4 => assets_present(dir, EN_TR_ASSETS),
    }
}

fn dir_disk_bytes(dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(dir) else {
        return 0;
    };
    rd.filter_map(Result::ok)
        .filter_map(|e| e.metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.len())
        .sum()
}

/// Returns `true` when all required files for `pair_id` are already installed under `models_root`.
pub fn is_firefox_pair_installed(models_root: &Path, pair_id: &str) -> bool {
    let Some(spec) = find_firefox_pair(pair_id) else {
        return false;
    };
    firefox_pair_dir(models_root, pair_id).is_some_and(|d| pair_files_present(&d, spec.format))
}

/// Returns `true` when all required offline INT8 pair(s) for `(source_lang -> target_lang)` are
/// already installed on disk (1 pack for direct, both hop packs for 2-hop English pivot).
pub fn is_offline_route_ready(model_dir: &Path, source_lang: &str, target_lang: &str) -> bool {
    let route = resolve_offline_route(source_lang, target_lang);
    let required = route.required_pairs();
    if required.is_empty() {
        return false;
    }
    let root = models_root_dir(model_dir);
    required.iter().all(|pair_id| {
        if is_firefox_pair_installed(&root, pair_id) {
            return true;
        }
        // Backwards compatibility for explicit legacy `opus-mt-tc-big-en-tr` directory.
        *pair_id == "en-tr" && ModelPaths::from_dir(model_dir).all_present()
    })
}

/// Lists all 32 verified offline INT8 packs (24 Firefox INT8 + 8 Opus-MT INT8) along with their
/// on-disk install status & byte size.
pub fn list_firefox_pair_statuses(model_dir: &Path) -> Vec<OfflinePairInfo> {
    let root = models_root_dir(model_dir);
    FIREFOX_PAIR_REGISTRY
        .iter()
        .map(|spec| {
            let dir = firefox_pair_dir(&root, spec.pair_id)
                .unwrap_or_else(|| root.join(format!("firefox-{}-int8", spec.pair_id)));
            let installed = pair_files_present(&dir, spec.format);
            let disk_bytes = if installed { dir_disk_bytes(&dir) } else { 0 };
            OfflinePairInfo {
                pair_id: spec.pair_id.to_string(),
                src: spec.src.to_string(),
                dst: spec.dst.to_string(),
                engine: spec.format.engine_tag().to_string(),
                approx_mb: spec.approx_mb,
                installed,
                disk_bytes,
            }
        })
        .collect()
}

impl ModelPaths {
    /// Builds expected file paths for a Mozilla Firefox / Bergamot Student INT8 pack inside `dir`.
    pub fn firefox_from_dir(dir: &Path) -> Self {
        Self {
            format: ModelFormat::FirefoxBergamotInt8,
            encoder: dir.join("encoder_model.int8.onnx"),
            decoder_merged: dir.join("decoder_model_merged.int8.onnx"),
            tokenizer: dir.join("source.spm"),
            vocab: dir.join("vocab.json"),
            target_vocab: dir.join("target_vocab.json"),
            config: dir.join("model.yml"),
            generation_config: dir.join("model.yml"),
        }
    }

    /// Builds expected file paths for a Xenova/Helsinki-NLP Opus-MT INT8 pack inside `dir`.
    pub fn opus_int8_from_dir(dir: &Path) -> Self {
        Self {
            format: ModelFormat::OpusMtInt8,
            encoder: dir.join("encoder_model_int8.onnx"),
            decoder_merged: dir.join("decoder_model_merged_int8.onnx"),
            tokenizer: dir.join("source.spm"),
            vocab: dir.join("vocab.json"),
            target_vocab: dir.join("vocab.json"),
            config: dir.join("config.json"),
            generation_config: dir.join("config.json"),
        }
    }

    /// Builds expected file paths for the legacy `opus-mt-tc-big-en-tr` INT8+Q4 directory layout.
    pub fn legacy_from_dir(dir: &Path) -> Self {
        Self {
            format: ModelFormat::LegacyOpusMtQ4,
            encoder: dir.join("encoder_model_int8.onnx"),
            decoder_merged: dir.join("decoder_model_merged_q4.onnx"),
            tokenizer: dir.join("tokenizer.json"),
            vocab: dir.join("vocab.json"),
            target_vocab: dir.join("vocab.json"),
            config: dir.join("config.json"),
            generation_config: dir.join("generation_config.json"),
        }
    }

    /// Auto-detects format from `dir`: prefers Firefox/Bergamot INT8 unless the directory
    /// contains a complete Opus-MT INT8 or legacy `opus-mt-tc-big-en-tr` layout.
    pub fn from_dir(dir: &Path) -> Self {
        if assets_present(dir, FIREFOX_EN_TR_ASSETS) {
            return Self::firefox_from_dir(dir);
        }
        if assets_present(dir, OPUS_INT8_REQUIRED_FILES) {
            return Self::opus_int8_from_dir(dir);
        }
        if assets_present(dir, EN_TR_ASSETS) {
            return Self::legacy_from_dir(dir);
        }
        let is_explicit_legacy_dir = dir
            .file_name()
            .and_then(|n| n.to_str())
            .is_some_and(|n| n.eq_ignore_ascii_case("opus-mt-tc-big-en-tr"));
        if is_explicit_legacy_dir {
            Self::legacy_from_dir(dir)
        } else {
            Self::firefox_from_dir(dir)
        }
    }

    /// Returns `true` when every required model, tokenizer, and config file for this format exists on disk.
    pub fn all_present(&self) -> bool {
        let base = self.encoder.parent().unwrap_or(Path::new("."));
        match self.format {
            ModelFormat::FirefoxBergamotInt8 => assets_present(base, FIREFOX_EN_TR_ASSETS),
            ModelFormat::OpusMtInt8 => assets_present(base, OPUS_INT8_REQUIRED_FILES),
            ModelFormat::LegacyOpusMtQ4 => assets_present(base, EN_TR_ASSETS),
        }
    }
}

/// Ensures any registered offline INT8 pair (Firefox INT8 SSRU or Xenova Opus-MT INT8) exists
/// on disk, downloading missing assets atomically with pinned SHA-256 verification and optional
/// live progress callbacks.
pub fn ensure_firefox_pair_model(
    model_dir: &Path,
    pair_id: &str,
    allow_download: bool,
    on_progress: Option<&(dyn Fn(DownloadProgressEvent) + Send + Sync)>,
) -> Result<ModelPaths, TranslateError> {
    let spec = find_firefox_pair(pair_id)
        .ok_or_else(|| TranslateError::ModelMissing(format!("unknown offline pair: {pair_id}")))?;
    let root = models_root_dir(model_dir);
    let pair_dir = firefox_pair_dir(&root, spec.pair_id)
        .ok_or_else(|| TranslateError::ModelMissing(format!("unknown offline pair: {pair_id}")))?;
    fs::create_dir_all(&pair_dir)?;

    let assets: Vec<(&str, &str, u64, Option<&str>)> = match spec.format {
        ModelFormat::FirefoxBergamotInt8 => vec![
            (
                "encoder_model.int8.onnx",
                "encoder_model.int8.onnx",
                1_000_000,
                Some(spec.encoder_sha256),
            ),
            (
                "decoder_model_merged.int8.onnx",
                "decoder_model_merged.int8.onnx",
                1_000_000,
                Some(spec.decoder_sha256),
            ),
            ("source.spm", "source.spm", 100_000, spec.spm_sha256),
            (
                "vocab.json",
                "vocab.json",
                100_000,
                if spec.pair_id == "en-tr" {
                    FIREFOX_EN_TR_ASSETS[3].pinned_sha256
                } else {
                    None
                },
            ),
            (
                "target_vocab.json",
                "target_vocab.json",
                100_000,
                if spec.pair_id == "en-tr" {
                    FIREFOX_EN_TR_ASSETS[4].pinned_sha256
                } else {
                    None
                },
            ),
            (
                "model.yml",
                "model.yml",
                200,
                if spec.pair_id == "en-tr" {
                    FIREFOX_EN_TR_ASSETS[5].pinned_sha256
                } else {
                    None
                },
            ),
        ],
        ModelFormat::OpusMtInt8 | ModelFormat::LegacyOpusMtQ4 => vec![
            (
                "onnx/encoder_model_int8.onnx",
                "encoder_model_int8.onnx",
                1_000_000,
                Some(spec.encoder_sha256),
            ),
            (
                "onnx/decoder_model_merged_int8.onnx",
                "decoder_model_merged_int8.onnx",
                1_000_000,
                Some(spec.decoder_sha256),
            ),
            ("source.spm", "source.spm", 100_000, spec.spm_sha256),
            ("vocab.json", "vocab.json", 100_000, None),
            ("config.json", "config.json", 200, None),
        ],
    };

    let total_files = assets.len();
    for (idx, (remote_rel, local_name, min_bytes, pinned_sha)) in assets.iter().enumerate() {
        let dest = pair_dir.join(local_name);
        let valid = fs::metadata(&dest)
            .map(|m| m.is_file() && m.len() >= *min_bytes)
            .unwrap_or(false);
        if valid {
            if let Some(cb) = on_progress {
                cb(DownloadProgressEvent {
                    pair_id: spec.pair_id.to_string(),
                    file_name: (*local_name).to_string(),
                    file_index: idx + 1,
                    total_files,
                    bytes_downloaded: *min_bytes,
                    total_bytes: *min_bytes,
                    percent: (((idx + 1) as f32) / (total_files as f32) * 100.0).min(100.0),
                });
            }
            continue;
        }
        if !allow_download {
            return Err(TranslateError::ModelMissing(dest.display().to_string()));
        }

        let url = match spec.format {
            ModelFormat::FirefoxBergamotInt8 => {
                format!("{FIREFOX_HF_REPO_BASE}/{}/{remote_rel}", spec.pair_id)
            }
            ModelFormat::OpusMtInt8 | ModelFormat::LegacyOpusMtQ4 => {
                format!(
                    "{XENOVA_HF_BASE}/opus-mt-{}/resolve/main/{remote_rel}",
                    spec.pair_id
                )
            }
        };
        tracing::info!(
            pair = spec.pair_id,
            engine = spec.format.engine_tag(),
            file = local_name,
            %url,
            "downloading verified offline INT8 model asset"
        );
        download_verified_atomic_with_progress(
            &url,
            &dest,
            *min_bytes,
            *pinned_sha,
            on_progress.map(|cb| (cb, spec.pair_id, *local_name, idx, total_files)),
        )?;
    }

    Ok(match spec.format {
        ModelFormat::FirefoxBergamotInt8 => ModelPaths::firefox_from_dir(&pair_dir),
        ModelFormat::OpusMtInt8 => ModelPaths::opus_int8_from_dir(&pair_dir),
        ModelFormat::LegacyOpusMtQ4 => ModelPaths::legacy_from_dir(&pair_dir),
    })
}

/// Deletes an installed Firefox INT8 pair directory to reclaim disk space.
/// Strictly validates `pair_id` against `FIREFOX_PAIR_REGISTRY`.
pub fn delete_firefox_pair_model(model_dir: &Path, pair_id: &str) -> Result<bool, TranslateError> {
    let Some(pair_dir) = firefox_pair_dir(&models_root_dir(model_dir), pair_id) else {
        return Err(TranslateError::ModelMissing(format!(
            "unknown offline pair: {pair_id}"
        )));
    };
    if pair_dir.is_dir() {
        fs::remove_dir_all(&pair_dir)?;
        tracing::info!(pair = pair_id, dir = %pair_dir.display(), "deleted offline INT8 language pack");
        Ok(true)
    } else {
        Ok(false)
    }
}

/// Ensures all local ONNX EN->TR model files exist in `model_dir`, downloading missing ones
/// atomically with streaming SHA-256 integrity verification.
pub fn ensure_en_tr_model(
    model_dir: &Path,
    allow_download: bool,
) -> Result<ModelPaths, TranslateError> {
    fs::create_dir_all(model_dir)?;
    let paths = ModelPaths::from_dir(model_dir);
    let (repo_base, specs) = match paths.format {
        ModelFormat::FirefoxBergamotInt8 => (FIREFOX_HF_REPO_BASE, FIREFOX_EN_TR_ASSETS),
        ModelFormat::OpusMtInt8 => (FIREFOX_HF_REPO_BASE, FIREFOX_EN_TR_ASSETS),
        ModelFormat::LegacyOpusMtQ4 => (LEGACY_HF_REPO_BASE, EN_TR_ASSETS),
    };

    for spec in specs {
        let dest = model_dir.join(spec.local_filename);
        let valid = fs::metadata(&dest)
            .map(|m| m.is_file() && m.len() >= spec.min_bytes)
            .unwrap_or(false);
        if valid {
            continue;
        }
        if !allow_download {
            return Err(TranslateError::ModelMissing(dest.display().to_string()));
        }

        let url = format!("{repo_base}/{}", spec.remote_rel_path);
        tracing::info!(
            file = spec.local_filename,
            format = ?paths.format,
            %url,
            "downloading compact ONNX EN->TR model asset"
        );
        download_verified_atomic(&url, &dest, spec.min_bytes, spec.pinned_sha256)?;
    }

    for old_name in LEGACY_CLEANUP_FILES {
        let old_path = model_dir.join(old_name);
        if old_path.is_file() {
            let _ = fs::remove_file(&old_path);
        }
    }

    Ok(paths)
}

/// Downloads `url` to a temporary `.part` file while computing streaming SHA-256, verifies
/// against `pinned_sha256` (or HuggingFace LFS `X-Linked-Etag` / `ETag` SHA-256 header when
/// present), and atomically renames into `dest`.
pub(crate) fn download_verified_atomic(
    url: &str,
    dest: &Path,
    min_bytes: u64,
    pinned_sha256: Option<&str>,
) -> Result<String, TranslateError> {
    download_verified_atomic_with_progress(url, dest, min_bytes, pinned_sha256, None)
}

pub(crate) type ProgressContext<'a> = (
    &'a (dyn Fn(DownloadProgressEvent) + Send + Sync),
    &'a str,
    &'a str,
    usize,
    usize,
);

/// Streams `url` into a temporary `.part` file with optional live progress reporting, verifies
/// minimum size and pinned SHA-256 (or Hugging Face LFS ETag), and atomically renames into `dest`.
pub(crate) fn download_verified_atomic_with_progress(
    url: &str,
    dest: &Path,
    min_bytes: u64,
    pinned_sha256: Option<&str>,
    progress_ctx: Option<ProgressContext<'_>>,
) -> Result<String, TranslateError> {
    let part_path = dest.with_extension("part");
    let tls = ureq::tls::TlsConfig::builder()
        .provider(ureq::tls::TlsProvider::NativeTls)
        .root_certs(ureq::tls::RootCerts::PlatformVerifier)
        .build();
    let config = ureq::Agent::config_builder()
        .tls_config(tls.clone())
        .timeout_global(Some(std::time::Duration::from_secs(300)))
        .user_agent(CHROME_USER_AGENT)
        .build();
    let agent: ureq::Agent = config.into();

    // When no pinned SHA-256 was provided, probe `HEAD` without following redirects so we
    // capture HuggingFace's authoritative LFS SHA-256 (`X-Linked-ETag`) BEFORE redirecting
    // to Xet CDN (`cdn.hf.co/xet-bridge`), whose final `ETag` is a 64-hex BLAKE3 `X-Xet-Hash`
    // rather than SHA-256.
    let pre_redirect_sha256 = if pinned_sha256.is_none() {
        let head_cfg = ureq::Agent::config_builder()
            .tls_config(tls)
            .timeout_global(Some(std::time::Duration::from_secs(20)))
            .max_redirects(0)
            .http_status_as_error(false)
            .user_agent(CHROME_USER_AGENT)
            .build();
        let head_agent: ureq::Agent = head_cfg.into();
        head_agent.head(url).call().ok().and_then(|resp| {
            resp.headers()
                .get("x-linked-etag")
                .and_then(|v| v.to_str().ok())
                .and_then(extract_sha256_etag)
        })
    } else {
        None
    };

    let response = agent
        .get(url)
        .call()
        .map_err(|e| TranslateError::DownloadFailed {
            url: url.to_string(),
            reason: e.to_string(),
        })?;

    let content_length = response
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|s| s.parse::<u64>().ok())
        .unwrap_or(0);

    // Prefer pinned digest, then pre-redirect `X-Linked-ETag`, then final `X-Linked-ETag`.
    // Never treat a bare Xet CDN `ETag` (64-hex BLAKE3 `X-Xet-Hash`) as SHA-256.
    let header_sha256 = pre_redirect_sha256.or_else(|| {
        let has_xet = response.headers().contains_key("x-xet-hash")
            || response.get_uri().to_string().contains("xet-bridge");
        let h = response.headers().get("x-linked-etag").or_else(|| {
            if has_xet {
                None
            } else {
                response.headers().get("etag")
            }
        });
        h.and_then(|v| v.to_str().ok())
            .and_then(extract_sha256_etag)
    });
    let expected_sha256 = pinned_sha256
        .map(|s| s.to_ascii_lowercase())
        .or(header_sha256);

    let mut reader = response.into_body().into_reader();
    let mut file = File::create(&part_path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    let mut written = 0u64;
    let mut last_reported = 0u64;

    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        file.write_all(&buf[..n])?;
        written = written.saturating_add(n as u64);

        if let Some((cb, pair_id, file_name, file_idx, total_files)) = progress_ctx
            && written.saturating_sub(last_reported) >= 262_144
        {
            last_reported = written;
            let file_frac = if content_length > 0 {
                (written as f32 / content_length as f32).clamp(0.0, 1.0)
            } else {
                0.5
            };
            let overall = ((file_idx as f32 + file_frac) / (total_files.max(1) as f32)) * 100.0;
            cb(DownloadProgressEvent {
                pair_id: pair_id.to_string(),
                file_name: file_name.to_string(),
                file_index: file_idx + 1,
                total_files,
                bytes_downloaded: written,
                total_bytes: content_length,
                percent: overall.clamp(0.0, 99.9),
            });
        }
    }
    file.flush()?;
    drop(file);

    if written < min_bytes {
        let _ = fs::remove_file(&part_path);
        return Err(TranslateError::DownloadFailed {
            url: url.to_string(),
            reason: format!("downloaded only {written} bytes (expected >= {min_bytes})"),
        });
    }

    let actual_sha256 = encode_hex_lower(&hasher.finalize());
    if let Some(expected) = expected_sha256
        && actual_sha256 != expected
    {
        let _ = fs::remove_file(&part_path);
        return Err(TranslateError::DownloadFailed {
            url: url.to_string(),
            reason: format!(
                "SHA-256 integrity mismatch: expected {expected}, computed {actual_sha256}"
            ),
        });
    }

    if dest.exists() {
        fs::remove_file(dest)?;
    }
    fs::rename(&part_path, dest)?;

    if let Some((cb, pair_id, file_name, file_idx, total_files)) = progress_ctx {
        cb(DownloadProgressEvent {
            pair_id: pair_id.to_string(),
            file_name: file_name.to_string(),
            file_index: file_idx + 1,
            total_files,
            bytes_downloaded: written,
            total_bytes: content_length.max(written),
            percent: (((file_idx + 1) as f32) / (total_files.max(1) as f32) * 100.0).min(100.0),
        });
    }

    tracing::info!(
        file = %dest.display(),
        mb = format_args!("{:.2}", written as f64 / (1024.0 * 1024.0)),
        sha256 = &actual_sha256[..12],
        "verified model asset ready"
    );
    Ok(actual_sha256)
}

fn extract_sha256_etag(raw: &str) -> Option<String> {
    let cleaned = raw
        .trim()
        .trim_start_matches("W/")
        .trim_matches('"')
        .to_ascii_lowercase();
    if cleaned.len() == 64 && cleaned.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(cleaned)
    } else {
        None
    }
}

fn encode_hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_sha256_hex_accurately() {
        assert_eq!(encode_hex_lower(&[0x00, 0x0f, 0xab, 0xff]), "000fabff");
    }

    #[test]
    fn parses_lfs_sha256_etags_and_rejects_short_etags() {
        let valid = "\"58BFC076347346049A52A8D53B1F6E4664AF74E9737ADED374D7D1F78805F46E\"";
        assert_eq!(
            extract_sha256_etag(valid).as_deref(),
            Some("58bfc076347346049a52a8d53b1f6e4664af74e9737aded374d7d1f78805f46e")
        );
        assert!(extract_sha256_etag("\"1a2b3c4d\"").is_none());
        assert!(extract_sha256_etag("W/\"not-a-sha256\"").is_none());
    }

    #[test]
    fn selects_firefox_int8_by_default_and_legacy_for_opus_dir() {
        let default_paths = ModelPaths::from_dir(Path::new("models/firefox-en-tr-int8"));
        assert_eq!(default_paths.format, ModelFormat::FirefoxBergamotInt8);

        let legacy_paths = ModelPaths::from_dir(Path::new("models/opus-mt-tc-big-en-tr"));
        assert_eq!(legacy_paths.format, ModelFormat::LegacyOpusMtQ4);
    }

    #[test]
    fn resolves_direct_pivot_and_unsupported_offline_routes() {
        assert_eq!(FIREFOX_PAIR_REGISTRY.len(), 32);
        assert_eq!(
            resolve_offline_route("en", "tr"),
            OfflineRoute::Direct {
                pair: "en-tr".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("auto", "tr"),
            OfflineRoute::Direct {
                pair: "en-tr".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("en", "zh-CN"),
            OfflineRoute::Direct {
                pair: "en-zh".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("de", "en"),
            OfflineRoute::Direct {
                pair: "de-en".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("tr", "en"),
            OfflineRoute::Direct {
                pair: "tr-en".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("ja", "en"),
            OfflineRoute::Direct {
                pair: "ja-en".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("en", "sv"),
            OfflineRoute::Direct {
                pair: "en-sv".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("de", "tr"),
            OfflineRoute::Pivot {
                hop1: "de-en".to_string(),
                hop2: "en-tr".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("ja", "tr"),
            OfflineRoute::Pivot {
                hop1: "ja-en".to_string(),
                hop2: "en-tr".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("ko", "tr"),
            OfflineRoute::Pivot {
                hop1: "ko-en".to_string(),
                hop2: "en-tr".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("zh-CN", "tr"),
            OfflineRoute::Pivot {
                hop1: "zh-en".to_string(),
                hop2: "en-tr".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("tr", "de"),
            OfflineRoute::Pivot {
                hop1: "tr-en".to_string(),
                hop2: "en-de".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("sv", "tr"),
            OfflineRoute::Pivot {
                hop1: "sv-en".to_string(),
                hop2: "en-tr".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("ru", "tr"),
            OfflineRoute::Pivot {
                hop1: "ru-en".to_string(),
                hop2: "en-tr".to_string()
            }
        );
        assert_eq!(
            resolve_offline_route("uk", "es"),
            OfflineRoute::Pivot {
                hop1: "uk-en".to_string(),
                hop2: "en-es".to_string()
            }
        );
        assert_eq!(resolve_offline_route("el", "en"), OfflineRoute::Unsupported);

        // Path traversal rejected by allowlist.
        assert!(firefox_pair_dir(Path::new("models"), "../evil").is_none());
        assert_eq!(
            firefox_pair_dir(Path::new("models"), "ja-en"),
            Some(PathBuf::from("models/opus-ja-en-int8"))
        );
        assert_eq!(
            models_root_dir(Path::new("C:/data/models/firefox-en-tr-int8")),
            PathBuf::from("C:/data/models")
        );
        assert_eq!(
            models_root_dir(Path::new("C:/data/models/opus-ja-en-int8")),
            PathBuf::from("C:/data/models")
        );
    }
}
