use crate::json::Json;
use std::collections::BTreeMap;
use std::io::{self, Write};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Mutex};

static OUT: Mutex<()> = Mutex::new(());

// Set in api mode: events go to the subscriber of their id and never to stdout,
// where an unread pipe would block the engine.
pub static API: AtomicBool = AtomicBool::new(false);
// A failed GPU step ends in a normal `done`; the log is the only place that tells.
// One answer is written at a time, so this belongs to the latest subscriber.
static FAILED: AtomicBool = AtomicBool::new(false);

static SUBS: Mutex<BTreeMap<String, mpsc::Sender<Json>>> = Mutex::new(BTreeMap::new());

pub fn subscribe(id: &str) -> mpsc::Receiver<Json> {
    let (tx, rx) = mpsc::channel();
    FAILED.store(false, Ordering::Relaxed);
    SUBS.lock().unwrap_or_else(|e| e.into_inner()).insert(id.to_string(), tx);
    rx
}

pub fn unsubscribe(id: &str) {
    SUBS.lock().unwrap_or_else(|e| e.into_inner()).remove(id);
}

pub fn send(msg: &Json) {
    if API.load(Ordering::Relaxed) {
        let subs = SUBS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(tx) = msg.str_of("id").and_then(|id| subs.get(id)) {
            let mut msg = msg.clone();
            if msg.str_of("type") == Some("done") {
                msg.push("failed", FAILED.load(Ordering::Relaxed));
            }
            let _ = tx.send(msg);
        }
        return;
    }
    let body = msg.to_string();
    let len = (body.len() as u32).to_le_bytes();
    let _guard = OUT.lock().unwrap_or_else(|e| e.into_inner());
    let stdout = io::stdout();
    let mut out = stdout.lock();
    let _ = out.write_all(&len);
    let _ = out.write_all(body.as_bytes());
    let _ = out.flush();
}

pub fn log(level: &str, msg: impl AsRef<str>) {
    let msg = msg.as_ref();
    if msg.starts_with("GPU forward failed") {
        FAILED.store(true, Ordering::Relaxed);
    }
    eprintln!("[{level}] {msg}");
}
