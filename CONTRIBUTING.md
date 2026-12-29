# Contributing to Velox Overlay

Thank you for your interest in contributing to **Velox Overlay**!

Before making changes, read the **[Codebase & Architecture Guide](docs/CODEBASE_GUIDE.md)** for the full module map, 5-thread runtime diagram, frame lifecycle, and "where to edit" reference. You can also generate local API docs with `cargo doc --no-deps --lib --open`.

## Development Prerequisites (Windows 10 2004+ / Windows 11)

- **Rust 2024 toolchain** (`rustup update stable` with `clippy`)
- **Node.js 20+** (`npm`) for the Tauri v2 React 19 + strict TypeScript frontend (`ui/`)
- **Windows 10/11 SDK** (bundled with Visual Studio Build Tools C++ workload)

## Local Build & Verification Workflow

```powershell
# 1. Typecheck & build the Tauri v2 frontend
npm --prefix ui install
npm --prefix ui run build

# 2. Strict zero-warning lint across all Rust targets
cargo clippy --workspace --all-targets -- -D warnings

# 3. Run fast unit tests (headless-safe)
cargo test --lib

# 4. Run live hardware GPU / WinRT OCR / DirectComposition / DirectWrite integration tests
cargo test --test live_hardware_and_nmt -- --nocapture

# 5. Build optimized release binaries
cargo build --release --workspace
```

## Architecture & Engineering Invariants

When submitting pull requests, please uphold these core invariants:

1. **Zero Self-Capture Feedback Loop:** Every visible overlay HWND must call `SetWindowDisplayAffinity(hwnd, WDA_EXCLUDEFROMCAPTURE)` before showing so DXGI Desktop Duplication never captures translated output.
2. **Thread Affinity & `// SAFETY:` Documentation:**
   - All Win32 `HWND`, DirectComposition, and Direct2D calls run on the dedicated UI thread (`OverlayWindow` + `DirectCompositionRenderer`).
   - All DXGI `AcquireNextFrame` / `CopyResource` / `Flush` / `ReleaseFrame` calls run on the single capture thread (`DxgiDuplicator`).
   - Every `unsafe` FFI block MUST include a concise `// SAFETY:` comment documenting handle ownership, pointer lifetime, and thread-affinity invariants.
3. **1:1 Physical Pixel Coordinates Across DPIs:** The process declares `DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2` and configures Direct2D at `(96.0, 96.0)` DPI so 1 DIP == 1 physical pixel across 100%, 125%, 150%, and 200% monitors.
4. **Zero Idle GPU & Low-RAM Discipline:** Never poll-redraw when `OverlayScene` is unchanged; keep ONNX sessions lazy-loaded with arena off, thread spinning off, and idle working-set eviction enabled.
5. **SHA-256 Verified Asset Downloads:** Any new downloadable model must go through `download_verified_atomic(...)` with pinned SHA-256 or Hugging Face LFS `X-Linked-Etag` verification.
6. **Strict TypeScript & Bilingual UI:** Avoid `any` in `ui/src/`, and keep both Turkish (`TR`) and English (`EN`) entries updated in `ui/src/i18n.ts`.
