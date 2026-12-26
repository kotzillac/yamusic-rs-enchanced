//! Чистый звуковой тракт: декодирование, поток, ресемплинг, эквалайзер, кроссфейд, аудиовыход.

pub mod ahead;
pub mod decode;
pub mod eq;
pub mod fade;
pub(crate) mod fckrkn;
pub mod flac;
pub(crate) mod inserts;
pub mod output;
pub mod stream;
pub mod vibe;
