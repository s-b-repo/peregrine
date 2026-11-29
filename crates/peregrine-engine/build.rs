//! Embed build provenance (git revision, dirty flag, source-diff digest,
//! rustc version, build flags) for `peregrine_core::build_info!()`.
//! Never fails the build; see `peregrine-core/build_support/provenance.rs`.

#[path = "../peregrine-core/build_support/provenance.rs"]
mod provenance;

fn main() {
    provenance::emit();
}
